#!/usr/bin/env python3
"""Blind test for one recording.

The detector sees only ``--audio``. Ground truth is loaded *after* the
timeline is produced, and only to score it. This enforces the single-audio
runtime contract during evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dai_detect.evaluation import evaluate_events
from dai_detect.feed_identity import canonical_feed_key
from dai_detect.single_episode import SingleConfig, analyze_single, write_timeline

ACCEPTANCE = {
    "event_precision": 0.90,
    "event_recall": 0.90,
    "boundary_p95_s": 0.50,
    "false_positives_per_hour": 15.0,
}


def _load_ground_truth(
    path: Path,
) -> tuple[list[dict], float | None, dict, str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    review: dict = {}
    if isinstance(payload, list):
        ads = payload
        duration = None
        identity: dict = {}
        label_source = "unverified"
    else:
        ads = payload.get("ads") or []
        duration = payload.get("duration_s")
        audio_meta = payload.get("audio") or {}
        identity = {
            "source_sha256": str(
                payload.get("source_sha256") or audio_meta.get("source_sha256") or ""
            ),
            "audio_id": str(payload.get("audio_id") or audio_meta.get("id") or ""),
            "audio_id_kind": str(
                payload.get("audio_id_kind") or audio_meta.get("id_kind") or ""
            ),
        }
        label_source = str(payload.get("labels_source") or "unverified")
        review = dict(payload.get("boundary_review") or {})
        review.setdefault("no_ads_confirmed", payload.get("no_ads_confirmed"))
        review.setdefault("reviewer", payload.get("reviewer"))
        review.setdefault("reviewed_at", payload.get("reviewed_at"))
    rows = []
    for ad in ads:
        rows.append(
            {
                "start_s": float(ad["start_s"] if "start_s" in ad else ad["start"]),
                "end_s": float(ad["end_s"] if "end_s" in ad else ad["end"]),
                "type": str(ad.get("type") or ad.get("ad_type") or ""),
                "label_method": str(ad.get("label_method") or ""),
                "start_verified": ad.get("start_verified"),
                "end_verified": ad.get("end_verified"),
                "ambiguous_boundary": ad.get("ambiguous_boundary"),
                "host_read": bool(ad.get("host_read") or False),
                "ad_production_style": str(ad.get("ad_production_style") or ""),
            }
        )
    return rows, float(duration) if duration else None, identity, label_source, review


def _verify_human_labels(
    ads: list[dict], declared: str, review: dict | None = None
) -> tuple[str, list[str]]:
    """A ``human`` label must prove it came from listening to the audio.

    The release pipeline turns ASR segment timestamps into ad spans, so a
    label can say ``human`` while its boundaries are still an ASR artefact.
    Requiring a per-ad review method plus explicit start/end verification
    makes the claim auditable instead of aspirational.
    """
    if declared != "human":
        return declared, []
    problems: list[str] = []
    meta = review or {}
    if not str(meta.get("reviewer") or "").strip():
        problems.append("整集复核缺少 reviewer")
    if not str(meta.get("reviewed_at") or "").strip():
        problems.append("整集复核缺少 reviewed_at")
    if meta.get("listened") is not True:
        problems.append("整集复核未标记听过音频")
    if meta.get("ambiguous_boundary") is True:
        problems.append("整集复核标记为模糊边界")
    if not ads and meta.get("no_ads_confirmed") is not True:
        # 空广告集没有逐条检查可做，但它是误报率的分母，必须有整集确认。
        problems.append("空广告集缺少 no_ads_confirmed=true 的整集确认")
    problems.extend(
        f"广告 {ad['start_s']:.2f}-{ad['end_s']:.2f} 缺少 label_method=human_audio_review"
        for ad in ads
        if str(ad.get("label_method") or "") != "human_audio_review"
    )
    problems.extend(
        f"广告 {ad['start_s']:.2f}-{ad['end_s']:.2f} 的起止未逐条人工复核"
        for ad in ads
        if ad.get("start_verified") is not True or ad.get("end_verified") is not True
    )
    problems.extend(
        f"广告 {ad['start_s']:.2f}-{ad['end_s']:.2f} 被标记为模糊边界"
        for ad in ads
        if ad.get("ambiguous_boundary") is True
    )
    return ("unverified", problems) if problems else ("human", [])


def _scope_ground_truth(
    ads: list[dict], min_ad_s: float, target_scope: str = "all"
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Return ``(kept, excluded, ignored, host_read)`` under the product's definition.

    The decoder cannot emit an event shorter than ``min_ad_s``, so counting
    such an ad in the denominator would manufacture a guaranteed false
    negative. ``target_scope="produced"`` additionally keeps only ads whose
    ``ad_production_style`` is ``produced``; annotations without a style are
    excluded rather than assumed to be produced.

    ``ignored`` holds spans whose style is unknown (a prediction there cannot be
    judged), ``host_read`` holds the annotated non-target ad type: detecting it
    is reported separately instead of as a false positive.
    """
    kept: list[dict] = []
    excluded: list[dict] = []
    ignored: list[dict] = []
    host_read: list[dict] = []
    for ad in ads:
        style = str(ad.get("ad_production_style") or "").strip()
        target_ok = target_scope == "all" or style == "produced"
        if ad["end_s"] - ad["start_s"] >= min_ad_s and target_ok:
            kept.append(ad)
        else:
            excluded.append(ad)
            if style == "host_read":
                host_read.append(ad)
            elif style != "produced":
                ignored.append(ad)
    return kept, excluded, ignored, host_read


def _identity_checks(
    timeline_audio: dict,
    ground_truth: dict,
    input_is_local: bool,
    strict_audio_id: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(missing_fields, value_mismatches, warnings)``.

    Missing identity is a different failure from a mismatched identity: the
    former means the label cannot be proven to belong to any audio, the latter
    means it belongs to a different one. Neither is silently accepted.

    ``audio_id`` is a hash of decoded PCM, so it depends on the decoder build.
    When ``source_sha256`` proves the bytes are identical, a PCM-only drift is
    reported as a warning instead of a fatal mismatch (``strict_audio_id``
    restores the hard failure).
    """
    missing: list[str] = []
    mismatches: list[str] = []
    warnings: list[str] = []
    has_identity = bool(ground_truth.get("source_sha256") or ground_truth.get("audio_id"))
    if not has_identity:
        required = "audio_id 与 audio_id_kind"
        if input_is_local:
            required += "，以及 source_sha256"
        missing.append(f"真值缺少音频身份：必须提供 {required}")
        return missing, mismatches, warnings

    if not ground_truth.get("audio_id"):
        missing.append("真值缺少 audio_id（解码 PCM 内容指纹）")
    if not ground_truth.get("audio_id_kind"):
        missing.append("真值缺少 audio_id_kind")
    if input_is_local and not ground_truth.get("source_sha256"):
        missing.append("本地输入音频的真值缺少 source_sha256")

    gt_source = ground_truth.get("source_sha256") or ""
    input_source = timeline_audio.get("source_sha256") or ""
    source_verified = bool(gt_source) and gt_source == input_source
    if gt_source and input_source and not source_verified:
        mismatches.append("source_sha256 不匹配：输入音频与标注音频不是同一份")

    def record(message: str) -> None:
        if source_verified and not strict_audio_id:
            warnings.append(f"{message}（source_sha256 已确认字节一致，按解码器差异处理）")
        else:
            mismatches.append(message)

    gt_audio_id = ground_truth.get("audio_id") or ""
    input_audio_id = timeline_audio.get("id") or ""
    if gt_audio_id:
        if not input_audio_id:
            mismatches.append("时间轴缺少 audio_id，无法校验音频内容")
        elif gt_audio_id != input_audio_id:
            record("audio_id 不匹配：输入音频是另一个 DAI 变体")
    gt_kind = ground_truth.get("audio_id_kind") or ""
    input_kind = timeline_audio.get("id_kind") or ""
    if gt_kind and input_kind and gt_kind != input_kind:
        record(f"audio_id_kind 不一致（真值 {gt_kind}, 输入 {input_kind}）")
    return missing, mismatches, warnings


def _independence_check(
    timeline_audio: dict,
    model_meta: dict,
    feed: str,
    feed_url: str = "",
    feed_key: str = "",
) -> tuple[dict, list[str]]:
    """Verify the input was not part of the training set.

    ``data_version`` only proves that the model is a particular training batch;
    it cannot answer whether this exact audio or feed was seen during training.
    Models therefore carry an explicit training identity list.

    Feed isolation keys off ``feed_key`` (a hash of the canonical feed URL)
    rather than the display name: the same show may be listed under different
    names, and a renamed or re-hosted feed would otherwise slip through.
    """
    training = model_meta.get("training_identity") or {}
    training_ids = set(training.get("audio_ids") or [])
    training_hashes = set(training.get("source_sha256") or [])
    training_feeds = set(training.get("feeds") or [])
    training_keys = set(training.get("feed_keys") or [])
    audio_id = str(timeline_audio.get("id") or "")
    source_hash = str(timeline_audio.get("source_sha256") or "")
    key = feed_key or canonical_feed_key(feed, feed_url)
    problems: list[str] = []
    if not training_ids and not training_hashes and not training_feeds and not training_keys:
        problems.append("模型缺少 training_identity，无法证明盲测音频未参与训练")
    audio_seen = bool(
        (audio_id and audio_id in training_ids)
        or (source_hash and source_hash in training_hashes)
    )
    if audio_seen:
        problems.append("输入音频的 audio_id/source_sha256 出现在训练集")
    feed_seen = bool(
        (key in training_keys)
        or (training_keys == set() and feed and feed in training_feeds)
    )
    if feed_seen:
        problems.append(f"输入 feed {feed!r}（{key}）出现在训练集")
    if feed or key:
        scope = "same_feed_holdout" if feed_seen else "unseen_feed_blind_test"
    else:
        scope = "unknown_feed"
    independent = bool(
        (training_ids or training_hashes or training_feeds or training_keys)
        and not audio_seen
        and scope == "unseen_feed_blind_test"
    )
    return (
        {
            "audio_id_seen_in_training": audio_seen,
            "feed": feed,
            "feed_key": key,
            "feed_url": feed_url,
            "feed_seen_in_training": feed_seen,
            "scope": scope,
            "independent": independent,
        },
        problems,
    )


def _load_transcript_row(
    path: Path, audio_path: Path, feed: str
) -> dict | None:
    """Pick the transcript row for this audio (sha256 first, then unique feed)."""
    from dai_detect.audio import source_sha256

    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    digest = source_sha256(str(audio_path))
    for row in rows:
        if str(row.get("source_sha256") or "") == digest:
            return row
    if feed:
        matches = [row for row in rows if str(row.get("feed") or "") == feed]
        if len(matches) == 1:
            return matches[0]
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, help="唯一输入：一集完整音频")
    parser.add_argument("--model", type=Path, help="广告分类模型 JSON")
    parser.add_argument("--boundary-model", type=Path, help="边界模型 JSON")
    parser.add_argument("--ground-truth", type=Path, help="人工真值；检测完成后才读取")
    parser.add_argument("--out", type=Path, help="保存检测时间轴 JSON")
    parser.add_argument("--metrics", type=Path, help="保存评测指标 JSON")
    parser.add_argument("--threshold", type=float)
    # 解码滞回阈值此前只能由模型 threshold 推导（enter=threshold+0.05，
    # exit=enter-0.15），无法针对某一版模型做扫描；显式给值时覆盖推导结果。
    parser.add_argument("--enter-threshold", type=float, help="覆盖解码进入阈值")
    parser.add_argument("--exit-threshold", type=float, help="覆盖解码退出阈值")
    parser.add_argument("--min-ad", type=float, default=10.0)
    parser.add_argument(
        "--target-scope",
        choices=("all", "produced"),
        default="all",
        help="评测范围：all=全部已标注广告；produced=只算预录广告（与正式训练目标一致）",
    )
    parser.add_argument(
        "--allow-audio-mismatch",
        action="store_true",
        help="真值音频身份不匹配时仍评分（默认拒绝，避免评测另一个 DAI 变体）",
    )
    parser.add_argument(
        "--allow-unverified-ground-truth",
        action="store_true",
        help="真值缺少音频身份字段时仍评分（默认拒绝，仅用于调试）",
    )
    parser.add_argument(
        "--require-models",
        action="store_true",
        help="要求分类模型和边界模型都存在且 data_version 一致",
    )
    parser.add_argument(
        "--require-calibrated-models",
        action="store_true",
        help="要求两个模型都通过 deployment_calibration 校准验收",
    )
    parser.add_argument(
        "--debug-dump",
        default="",
        help="把窗口概率曲线与终点附近的边界分数写到该文件（长尾诊断用）",
    )
    parser.add_argument(
        "--feed",
        default="",
        help="输入音频所属节目；用于检查该 feed 是否参与训练",
    )
    parser.add_argument(
        "--feed-url",
        default="",
        help="输入的 RSS URL；有值时用规范化 URL 哈希做 feed 隔离",
    )
    parser.add_argument(
        "--feed-key",
        default="",
        help="已有的规范化 feed 标识（优先于 --feed-url）",
    )
    parser.add_argument(
        "--require-independent-test",
        action="store_true",
        help="要求输入音频和 feed 都未出现在训练集，否则拒绝验收",
    )
    parser.add_argument(
        "--allow-training-overlap",
        action="store_true",
        help="允许训练集音频/feed 参与评分（调试用，结果不算独立盲测）",
    )
    parser.add_argument(
        "--max-fp-per-hour",
        type=float,
        default=ACCEPTANCE["false_positives_per_hour"],
        help="盲测允许的最大每小时误报数；<=0 表示不检查",
    )
    parser.add_argument("--proxy")
    parser.add_argument(
        "--transcripts",
        type=Path,
        help="词级转写 JSONL；模型声明 speech_cues 时必需（模拟运行时离线 ASR）",
    )
    parser.add_argument(
        "--asr",
        action="store_true",
        help="没有 --transcripts 时调用离线 ASR 生成词级时间（需要 faster-whisper）",
    )
    parser.add_argument(
        "--asr-model",
        default="",
        help="离线 ASR 模型名或本地模型目录（默认 tiny）",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    model_expects_cues = False
    if args.model and Path(args.model).exists():
        try:
            payload = json.loads(Path(args.model).read_text(encoding="utf-8"))
            model_expects_cues = bool(payload.get("speech_cues"))
        except (OSError, ValueError):
            model_expects_cues = False

    transcript_row = (
        _load_transcript_row(args.transcripts, args.audio, args.feed)
        if args.transcripts and model_expects_cues
        else None
    ) or {}

    cfg = SingleConfig(
        min_ad_s=args.min_ad,
        enter_threshold=(
            args.enter_threshold if args.enter_threshold is not None else args.threshold
        ),
        exit_threshold=args.exit_threshold,
        model_path=str(args.model) if args.model else None,
        boundary_model_path=str(args.boundary_model) if args.boundary_model else None,
        proxy=args.proxy,
        transcript_segments=transcript_row.get("segments"),
        transcript_results=transcript_row.get("results"),
        auto_transcribe=bool(args.asr) and not args.transcripts,
        asr_model=args.asr_model or None,
        require_models=args.require_models,
        require_calibrated_models=args.require_calibrated_models,
        debug=bool(args.debug_dump),
    )
    progress = None if args.quiet else lambda message: print(message, file=sys.stderr, flush=True)
    timeline = analyze_single(args.audio, cfg, progress=progress)
    if args.debug_dump:
        debug = timeline.pop("_debug", {})
        debug["audio"] = str(args.audio)
        Path(args.debug_dump).parent.mkdir(parents=True, exist_ok=True)
        Path(args.debug_dump).write_text(
            json.dumps(debug, ensure_ascii=False), encoding="utf-8"
        )
    if args.out:
        write_timeline(args.out, timeline)

    print(json.dumps({"blind_detection": {"duration_s": timeline["duration_s"], "ads": timeline["ads"]}}, ensure_ascii=False))

    timeline_audio = timeline.get("audio") or {}
    independence, independence_problems = _independence_check(
        timeline_audio,
        timeline.get("model") or {},
        args.feed,
        feed_url=args.feed_url,
        feed_key=args.feed_key,
    )
    if independence_problems:
        for problem in independence_problems:
            print(f"[independence] {problem}", file=sys.stderr)
        overlap = bool(
            independence["audio_id_seen_in_training"]
            or independence["feed_seen_in_training"]
        )
        if not args.allow_training_overlap and (
            overlap or args.require_independent_test
        ):
            print(
                "[independence] 拒绝独立验收；调试可用 --allow-training-overlap",
                file=sys.stderr,
            )
            return 3
    if (
        args.require_independent_test
        and not independence["independent"]
        and not args.allow_training_overlap
    ):
        print(
            "[independence] 拒绝独立验收：必须提供未见过的 feed 且音频不在训练集",
            file=sys.stderr,
        )
        return 3

    if not args.ground_truth:
        return 0

    # Ground truth is read only after the timeline above is fixed.
    (
        ground_truth,
        gt_duration,
        gt_identity,
        label_source,
        review_meta,
    ) = _load_ground_truth(args.ground_truth)
    label_source, label_problems = _verify_human_labels(
        ground_truth, label_source, review_meta
    )
    reviewed_sha = str(review_meta.get("source_sha256") or "")
    if label_source == "human" and reviewed_sha != gt_identity["source_sha256"]:
        label_source = "unverified"
        label_problems.append(
            "人工复核绑定的 source_sha256 与真值音频不一致，拒绝按 human 验收"
        )
    for problem in label_problems:
        print(f"[labels] {problem}", file=sys.stderr)
    if label_problems and not args.allow_unverified_ground_truth:
        print(
            "[labels] 拒绝按 human 真值验收：每条广告都需要人工音频复核记录；"
            "仅调试时可用 --allow-unverified-ground-truth",
            file=sys.stderr,
        )
        return 3
    ground_truth, excluded_short_ads, ignored_ads, host_read_ads = _scope_ground_truth(
        ground_truth, args.min_ad, args.target_scope
    )
    style_counts: dict[str, int] = {}
    for ad in ground_truth:
        style = str(ad.get("ad_production_style") or "missing")
        style_counts[style] = style_counts.get(style, 0) + 1
    model_scope = (timeline.get("model") or {}).get("target_scope") or {}
    if (
        model_scope.get("ad_production_style") == "produced"
        and args.target_scope != "produced"
    ):
        print(
            "[scope] 模型按 produced 训练，但评测范围是 all；host_read 广告会被算作漏检",
            file=sys.stderr,
        )
    input_is_local = bool(timeline_audio.get("source_sha256"))
    missing, mismatches, identity_warnings = _identity_checks(
        timeline_audio, gt_identity, input_is_local
    )
    for warning in identity_warnings:
        print(f"[identity-warn] {warning}", file=sys.stderr)
    if missing:
        for problem in missing:
            print(f"[identity] {problem}", file=sys.stderr)
        if not args.allow_unverified_ground_truth:
            print(
                "[identity] 拒绝评分：真值必须携带可校验的音频身份；"
                "仅调试时可用 --allow-unverified-ground-truth",
                file=sys.stderr,
            )
            return 3
    if mismatches:
        for problem in mismatches:
            print(f"[identity] {problem}", file=sys.stderr)
        if not args.allow_audio_mismatch:
            print(
                "[identity] 拒绝评分：真值与输入音频不是同一份；"
                "确认无误可用 --allow-audio-mismatch 覆盖",
                file=sys.stderr,
            )
            return 3
    metrics = evaluate_events(
        timeline["ads"],
        ground_truth,
        duration_s=timeline["duration_s"] or gt_duration,
        ignored=ignored_ads,
        separate=host_read_ads,
    )
    acceptance = {
        **ACCEPTANCE,
        "false_positives_per_hour": args.max_fp_per_hour,
    }
    empty_ground_truth = int(metrics.get("ground_truth_events") or 0) == 0
    if empty_ground_truth:
        # 无广告集没有 precision/recall/P95 可算；唯一可验收的是"完全没误报"。
        checks = {
            "event_precision": None,
            "event_recall": None,
            "boundary_p95_s": None,
            "false_positives_per_hour": (
                True
                if args.max_fp_per_hour <= 0
                else bool(
                    metrics["false_positives_per_hour"] is not None
                    and metrics["false_positives_per_hour"] <= args.max_fp_per_hour
                )
            ),
            "zero_false_positives": int(metrics.get("false_positives") or 0) == 0,
        }
        passed = all(value for value in checks.values() if value is not None)
    else:
        checks = {
            "event_precision": (
                metrics["event_precision"] is not None
                and metrics["event_precision"] >= acceptance["event_precision"]
            ),
            "event_recall": (
                metrics["event_recall"] is not None
                and metrics["event_recall"] >= acceptance["event_recall"]
            ),
            "boundary_p95_s": (
                metrics["boundary_p95_s"] is not None
                and metrics["boundary_p95_s"] <= acceptance["boundary_p95_s"]
            ),
            "false_positives_per_hour": (
                args.max_fp_per_hour <= 0
                or (
                    metrics["false_positives_per_hour"] is not None
                    and metrics["false_positives_per_hour"] <= args.max_fp_per_hour
                )
            ),
        }
        passed = all(checks.values())
    report = {
        "audio": args.audio,
        "duration_s": timeline["duration_s"],
        "model": timeline["model"],
        "metrics": {key: metrics[key] for key in (
            "event_precision",
            "event_recall",
            "event_f1",
            "boundary_p95_s",
            "boundary_mean_s",
            "boundary_start_p95_s",
            "boundary_end_p95_s",
            "boundary_max_p95_s",
            "false_positives_per_hour",
            "matched",
            "false_positives",
            "false_negatives",
            "predicted_events",
            "evaluated_predictions",
            "ignored_predictions",
            "separate_predictions",
            "ground_truth_events",
            "iou_threshold",
        )},
        "acceptance": acceptance,
        "checks": checks,
        "passed": passed,
        "independence": independence,
        "labels_source": label_source,
        "label_problems": label_problems,
        "ground_truth_scope": {
            "min_ad_s": args.min_ad,
            "target_scope": args.target_scope,
            "kept_ads": len(ground_truth),
            "style_counts": style_counts,
            "excluded_ads": len(excluded_short_ads),
            "excluded_ads_s": [
                round(float(ad["end_s"] - ad["start_s"]), 3)
                for ad in excluded_short_ads
            ],
        },
        "performance_targets_met": (
            passed
            if independence["independent"] and label_source == "human"
            else None
        ),
        "performance_targets_source": (
            "independent_human_ground_truth"
            if independence["independent"] and label_source == "human"
            else "not_independent_or_non_human_labels"
        ),
        "matches": metrics["matches"],
        "unmatched_predictions": metrics["unmatched_predictions"],
        "unmatched_ground_truth": metrics["unmatched_ground_truth"],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
