"""Single-recording blind DAI ad detection.

Runtime contract: the only input is one audio file (local path or URL). No
original audio, no sibling episodes, no transcript, no per-episode reference
material. Everything below is computed from that one decode pass.

Pipeline: 48 kHz stereo forensic decode -> 16 kHz mono acoustic decode ->
1.0 s windows every 0.5 s -> window ad probabilities -> temporal decode ->
boundary refinement -> timeline JSON.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .ad_classifier import HeuristicAdModel, load_ad_model
from .audio import DownmixResampler, iter_pcm_stereo, source_sha256
from .boundary_model import load_boundary_model, score_boundaries
from .decode_config import DEFAULT_MAX_GAP_S, DEFAULT_SEARCH_S, resolve_thresholds
from .features import FeatureExtractor
from .forensic import StereoForensicExtractor
from .refinement import refine_events
from .cue_rules import (
    rescue_missed_sponsor_reads,
    split_events_by_brand,
    suppress_bumper_reads,
    suppress_uncommercial_events,
    suppress_unanchored_events,
    trim_event_tails,
)
from .single_features import build_windows
from .speech_cues import (
    attach_speech_cues,
    align_to_segment_starts,
    marker_times,
    phrase_times,
    repeated_phrase_times,
    sponsor_phrase_times,
)
from .temporal_decoder import decode_windows

TIMELINE_VERSION = 1


@dataclass(frozen=True)
class SingleConfig:
    hop_s: float = 0.5
    span_s: float = 1.0
    min_ad_s: float = 10.0
    max_ad_s: float = 600.0
    # 必须与 decode_config 的训练默认值同源：训练不改这个值时用的是 8 s，
    # 推理若用 2 s，同一段概率序列会切出不同事件，训练指标就不描述部署行为。
    max_gap_s: float = DEFAULT_MAX_GAP_S
    enter_threshold: Optional[float] = None
    exit_threshold: Optional[float] = None
    search_s: float = DEFAULT_SEARCH_S
    refine: bool = True
    min_confidence: float = 0.0
    model_path: Optional[str] = None
    boundary_model_path: Optional[str] = None
    proxy: Optional[str] = None
    # 词级转写（运行时由离线 ASR 产生）。模型声明 speech_cues 时必须提供，
    # 否则内容线索会全为 0，等于让模型少看证据却照样输出结果。
    transcript_segments: Optional[list] = None
    # 逐段的 LLM 判定（品牌/是否广告）。只用于把连播广告位按品牌切成独立创意，
    # 缺失时该规则自动跳过，不影响其余流程。
    transcript_results: Optional[dict] = None
    # 诊断开关：把窗口概率曲线与事件端点附近的边界分数一并写进时间轴，
    # 用于离线分析长尾误差；默认关闭，不影响正常输出。
    debug: bool = False
    # 转写里的台标语/赞助商话术是声学之外的独立证据：默认开启这两条后处理规则。
    cue_rules: bool = True
    # 没有现成转写时允许调用离线 ASR（faster-whisper）生成词级时间。
    auto_transcribe: bool = False
    asr_model: Optional[str] = None
    require_models: bool = False
    require_calibrated_models: bool = False


def extract_features(
    src: str,
    proxy: Optional[str] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> tuple[dict, dict]:
    """Decode and extract both views from one stream."""
    collector = FeatureExtractor()
    forensic = StereoForensicExtractor()
    downmix = DownmixResampler()
    seconds = 0.0
    next_report = 60.0
    for block in iter_pcm_stereo(src, block_s=2.0, proxy=proxy):
        forensic.push(block)
        mono = downmix.push(block.mean(axis=1))
        collector.push(mono)
        seconds += len(block) / 48000.0
        if progress and seconds >= next_report:
            progress(f"  已处理 {int(seconds // 60)} 分钟")
            next_report += 60.0
    mono_payload = collector.finish()
    mono_payload["audio_id_kind"] = "downmix_48k_to_16k"
    return mono_payload, forensic.finish()


def _config_payload(cfg: "SingleConfig") -> dict:
    """Serialise the run config without embedding the word timings."""
    payload = asdict(cfg)
    payload.pop("transcript_segments", None)
    return payload


def _debug_payload(
    windows: dict,
    probabilities,
    decoded: list,
    ads: list[dict],
    change: Optional[dict],
) -> dict:
    """Per-episode diagnostics for the boundary long tail.

    只记录定位长尾所需的最小信息：窗口概率曲线（决定解码器在哪里结束事件）、
    解码器给出的原始区间，以及每条最终事件终点前后各一段 offset 分数曲线。
    边界分数是 10 ms 栅格，这里按 0.1 s 抽样，避免产物膨胀。
    """
    times = [float(value) for value in windows["times"]]
    scores = [float(value) for value in probabilities]
    payload = {
        "window_times": [round(value, 2) for value in times],
        "window_probabilities": [round(value, 3) for value in scores],
        "decoded": [
            {"start": round(float(event.start), 2), "end": round(float(event.end), 2)}
            for event in decoded
        ],
        "events": [
            {
                "start": round(float(ad.get("start_s", 0.0)), 2),
                "end": round(float(ad.get("end_s", 0.0)), 2),
                "decoded_start": (ad.get("evidence") or {}).get("decoded_start"),
                "decoded_end": (ad.get("evidence") or {}).get("decoded_end"),
            }
            for ad in ads
        ],
        "offset_profiles": [],
    }
    if not change:
        return payload
    grid_values = change.get("times")
    offset_values = change.get("offset_scores")
    onset_values = change.get("onset_scores")
    if grid_values is None or offset_values is None:
        return payload
    grid = [float(value) for value in grid_values]
    offset = [float(value) for value in offset_values]
    onset = [] if onset_values is None else [float(value) for value in onset_values]
    if not grid or not offset:
        return payload
    step_s = grid[1] - grid[0] if len(grid) > 1 else 0.01
    stride = max(1, int(round(0.1 / max(1e-6, step_s))))
    for ad in ads:
        end = float(ad.get("end_s", 0.0))
        low = bisect.bisect_left(grid, end - 3.0)
        high = bisect.bisect_right(grid, end + 22.0)
        payload["offset_profiles"].append(
            {
                "end": round(end, 2),
                "points": [
                    [
                        round(grid[index], 2),
                        round(offset[index], 3),
                        round(onset[index], 3) if index < len(onset) else None,
                    ]
                    for index in range(low, high, stride)
                ],
            }
        )
    return payload


def _calibration_problems(
    model: object, boundary_model: Optional[object]
) -> list[str]:
    """Return reasons the model artifacts fail strict calibration acceptance."""
    if isinstance(model, HeuristicAdModel):
        return ["广告分类器回退到了启发式实现，未通过校准验收"]
    if boundary_model is None:
        return ["边界模型缺失，未通过校准验收"]
    problems: list[str] = []
    classifier_calibration = getattr(model, "deployment_calibration", {}) or {}
    boundary_calibration = getattr(boundary_model, "deployment_calibration", {}) or {}
    for label, calibration in (
        ("分类模型", classifier_calibration),
        ("边界模型", boundary_calibration),
    ):
        if calibration.get("calibration_process_valid") is not True:
            problems.append(f"{label}的 calibration_process_valid 不为 true")
        if calibration.get("final_pipeline_valid") is not True:
            problems.append(f"{label}的 final_pipeline_valid 不为 true")
        if calibration.get("deployment_eligible") is not True:
            problems.append(f"{label}的 deployment_eligible 不为 true")
        if calibration.get("cv_quality") != "strict_nested_grouped_cv":
            problems.append(f"{label}的 cv_quality 不是 strict_nested_grouped_cv")
        if calibration.get("converged") is not True:
            problems.append(f"{label}的阈值校准未收敛")
    for key in ("onset_threshold", "offset_threshold"):
        left = classifier_calibration.get(key)
        right = boundary_calibration.get(key)
        if left is None or right is None:
            problems.append(f"分类模型与边界模型缺少一致的 {key}")
        elif abs(float(left) - float(right)) > 1e-6:
            problems.append(
                f"分类模型与边界模型的 {key} 不一致"
                f"（{float(left):.4f} vs {float(right):.4f}）"
            )
    return problems


def _slot(start: float, end: float, duration: float) -> str:
    if start < 120.0:
        return "pre_roll"
    if end > duration - 150.0:
        return "post_roll"
    return "mid_roll"


def analyze_single(
    src: str,
    cfg: SingleConfig | None = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    cfg = cfg or SingleConfig()
    if progress:
        progress(f"解码: {src}")
    mono, forensic = extract_features(src, proxy=cfg.proxy, progress=progress)
    duration = min(float(mono["duration_s"]), float(forensic["duration_s"]))

    windows = build_windows(mono, forensic, hop_s=cfg.hop_s, span_s=cfg.span_s)
    model = load_ad_model(cfg.model_path)
    boundary_model = load_boundary_model(cfg.boundary_model_path)
    if getattr(model, "speech_cues", False):
        if cfg.transcript_segments is None and cfg.auto_transcribe:
            from .asr import DEFAULT_ASR_MODEL, transcribe_words

            if progress:
                progress("转写: 离线 ASR 生成内容线索所需的词级时间")
            cfg = replace(
                cfg,
                transcript_segments=transcribe_words(src, model=cfg.asr_model or DEFAULT_ASR_MODEL),
            )
        if cfg.transcript_segments is None:
            raise ValueError(
                "模型需要内容线索（speech_cues），但未提供词级转写；"
                "请用 --asr 启用离线 ASR，或用 --transcripts 直接提供"
            )
    elif cfg.transcript_segments is not None:
        raise ValueError("模型未使用内容线索，但传入了词级转写，拒绝混用不同特征口径")
    if cfg.transcript_segments is not None:
        windows = attach_speech_cues(windows, cfg.transcript_segments)
    if cfg.require_models:
        if isinstance(model, HeuristicAdModel):
            raise ValueError("要求训练模型，但广告分类器回退到了启发式实现")
        if boundary_model is None:
            raise ValueError("要求训练模型，但边界模型缺失")
        if not getattr(model, "data_version", ""):
            raise ValueError("要求训练模型，但分类模型缺少 data_version")
        if not getattr(boundary_model, "data_version", ""):
            raise ValueError("要求训练模型，但边界模型缺少 data_version")
    if cfg.require_calibrated_models:
        problems = _calibration_problems(model, boundary_model)
        if problems:
            raise ValueError("严格校准部署检查失败：" + "；".join(problems))
    elif not isinstance(model, HeuristicAdModel):
        classifier_calibration = getattr(model, "deployment_calibration", {}) or {}
        boundary_calibration = (
            getattr(boundary_model, "deployment_calibration", {}) or {}
            if boundary_model is not None
            else {}
        )
        invalid = [
            calibration
            for calibration in (classifier_calibration, boundary_calibration)
            if calibration and calibration.get("calibration_process_valid") is not True
        ]
        if invalid and progress:
            progress(
                "警告: 模型 deployment_calibration 未通过校准验收；"
                "结果不能作为校准验收依据（严格模式请使用 --require-calibrated-models）"
            )
    if (
        boundary_model is not None
        and not isinstance(model, HeuristicAdModel)
        and getattr(model, "data_version", "")
        and getattr(boundary_model, "data_version", "")
        and model.data_version != boundary_model.data_version
    ):
        raise ValueError(
            "分类模型与边界模型的 data_version 不一致，拒绝混用不同训练批次"
        )
    if progress and isinstance(model, HeuristicAdModel):
        progress("警告: 未找到训练模型，使用启发式兜底（指标不可作为验收依据）")
    probabilities = model.predict(
        windows["features"], windows["names"], windows.get("times")
    )

    threshold = float(getattr(model, "threshold", 0.5))
    enter, exit_threshold = resolve_thresholds(
        threshold, cfg.enter_threshold, cfg.exit_threshold
    )

    decoded = decode_windows(
        windows["times"],
        probabilities,
        hop_s=cfg.hop_s,
        span_s=cfg.span_s,
        min_ad_s=cfg.min_ad_s,
        max_gap_s=cfg.max_gap_s,
        max_ad_s=cfg.max_ad_s,
        enter_threshold=enter,
        exit_threshold=exit_threshold,
    )

    change: Optional[dict] = None
    if cfg.refine:
        change = score_boundaries(mono, forensic, boundary_model)
        if cfg.transcript_segments is not None:
            change = {
                **change,
                "cue_starts": align_to_segment_starts(
                    marker_times(cfg.transcript_segments), cfg.transcript_segments
                ),
                "cue_phrases": phrase_times(cfg.transcript_segments),
            }
        events = refine_events(decoded, change, search_s=cfg.search_s, min_duration=cfg.min_ad_s)
        if cfg.transcript_segments is not None and cfg.cue_rules:
            # 文本证据在声学证据之外：先掐掉台标/预告语误报，再给未被覆盖的
            # 赞助商话术补事件（盲测里 16/21 的漏检都带明确开场话术）。
            events = suppress_bumper_reads(events, cfg.transcript_segments)
            anchors = sponsor_phrase_times(cfg.transcript_segments)
            events = rescue_missed_sponsor_reads(
                events,
                windows["times"],
                probabilities,
                anchors,
                cfg.min_ad_s,
                span_s=cfg.span_s,
            )
            # 兜底事件天然落在锚点上，这一步只会过滤既无话术、又远离所有
            # 话术锚点的检出（公告型 feed 里的台标/推广混入）。
            events = suppress_unanchored_events(events, anchors)
            if 0 < len(anchors) < 3:
                # 不念开场白、但会把同一段预录口播连读多次的节目（DSM 的
                # Verizon 读稿）：用“同集内重复的长段落”当锚点，门槛更高。
                repeated = repeated_phrase_times(cfg.transcript_segments)
                events = rescue_missed_sponsor_reads(
                    events,
                    windows["times"],
                    probabilities,
                    repeated,
                    cfg.min_ad_s,
                    span_s=cfg.span_s,
                    floor=0.45,
                )
            # 完全不宣告赞助商的节目（The Moth）里，故事段落和台内推广都没有
            # 商业措辞；只有带域名/优惠码/价格的检出才算第三方广告。
            events = suppress_uncommercial_events(events, cfg.transcript_segments, anchors)
            # 连播广告位里几条创意首尾相接，声学上没有边界；逐段品牌是唯一可靠的切口。
            events = split_events_by_brand(
                events, cfg.transcript_segments, cfg.transcript_results, cfg.min_ad_s
            )
            # 所有规则都可能留下“广告播完了还在继续”的尾巴；最后统一收紧，
            # 否则一条 21 s 创意会被拉成 45–70 s，IoU 刚好掉到匹配阈值以下。
            events = trim_event_tails(events, cfg.transcript_segments, anchors, cfg.min_ad_s)
    else:
        events = [
            {
                "start": round(event.start, 2),
                "end": round(event.end, 2),
                "start_s": round(event.start, 2),
                "end_s": round(event.end, 2),
                "duration_s": round(event.duration, 2),
                "confidence": round(min(0.99, event.probability), 3),
                "evidence": {
                    "mean_probability": round(event.probability, 3),
                    "peak_probability": round(event.peak, 3),
                    "refined": False,
                },
            }
            for event in decoded
        ]

    ads = []
    for event in events:
        if event["confidence"] < cfg.min_confidence:
            continue
        ads.append(
            {
                **event,
                "type": "third_party_inserted",
                "slot": _slot(event["start"], event["end"], duration),
            }
        )
    ads.sort(key=lambda item: item["start"])
    kind = "learned" if not isinstance(model, HeuristicAdModel) else "heuristic"
    payload = {
        "version": TIMELINE_VERSION,
        "mode": "single_recording_blind",
        "source": src,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_s": round(duration, 2),
        "audio": {
            "id": str(mono.get("audio_id", "")),
            "id_kind": str(mono.get("audio_id_kind", "")),
            "source_sha256": source_sha256(src),
        },
        "config": _config_payload(cfg),
        "model": {
            "classifier": kind,
            "source": getattr(model, "source", ""),
            "version": getattr(model, "model_version", ""),
            "data_version": getattr(model, "data_version", ""),
            "git_commit": getattr(model, "git_commit", ""),
            "threshold": threshold,
            "enter_threshold": round(enter, 3),
            "exit_threshold": round(exit_threshold, 3),
            "training_identity": getattr(model, "training_identity", {}) or {},
            "target_scope": getattr(model, "target_scope", {}) or {},
            "deployment_calibration": {
                "valid": (getattr(model, "deployment_calibration", {}) or {}).get(
                    "calibration_process_valid"
                ),
                "deployment_eligible": (
                    getattr(model, "deployment_calibration", {}) or {}
                ).get("deployment_eligible"),
            },
            "boundary": {
                "source": getattr(boundary_model, "source", ""),
                "version": getattr(boundary_model, "version", ""),
                "data_version": getattr(boundary_model, "data_version", ""),
                "git_commit": getattr(boundary_model, "git_commit", ""),
                "kind": getattr(boundary_model, "kind", "heuristic" if boundary_model is None else ""),
                "onset_threshold": getattr(boundary_model, "onset_threshold", None),
                "offset_threshold": getattr(boundary_model, "offset_threshold", None),
            },
        },
        "ads": ads,
        "stats": {
            "windows": int(len(windows["times"])),
            "window_hop_s": cfg.hop_s,
            "window_span_s": cfg.span_s,
            "mean_probability": round(float(probabilities.mean()), 4) if len(probabilities) else 0.0,
            "peak_probability": round(float(probabilities.max()), 4) if len(probabilities) else 0.0,
            "decoded_events": len(decoded),
        },
    }
    if progress:
        progress(f"完成: {len(ads)} 个广告区间")
    if cfg.debug:
        payload["_debug"] = _debug_payload(windows, probabilities, decoded, ads, change)
    return payload


def write_timeline(path: str | Path, timeline: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
