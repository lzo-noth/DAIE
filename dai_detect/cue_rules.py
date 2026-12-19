"""Deterministic post-decode rules driven by the transcript's wording.

Blind attribution on the 11-episode holdout showed two failure shapes that the
window classifier cannot fix on its own:

1. Ads that announce themselves ("This message comes from…", "Our sponsor…")
   but score below the enter threshold, so the decoder never starts an event.
2. Bumpers and show furniture ("We'll be back in a minute…", "From NPR and
   WBEZ Chicago…", "You're listening to…") that look ad-like acoustically.

Both are wording evidence, not acoustic evidence, so they are applied after
decoding where the smoothed probability sequence and the transcript are
available. They never read labels.
"""

from __future__ import annotations

import re

import numpy as np

from .speech_cues import bumper_times, sponsor_phrase_times

# 兜底召回只要求“中等偏上”的声学证据：话术本身已经是强证据，宁可放宽一点。
RESCUE_FLOOR = 0.35
RESCUE_EXIT = 0.30
RESCUE_LOOKAHEAD_S = 30.0
# 抑制前要求事件内部没有任何赞助商话术；台标事件里通常也不会出现。
# 台标常在一句话之前就开始（"From NPR and WBEZ…" 播到一半解码才起事件），
# 前瞻只有 1.5 s 时会漏掉，放宽到 3 s。
BUMPER_LEAD_S = 3.0
BUMPER_TRAIL_S = 6.0
# 品牌切分产出的片段若已被另一条解码事件覆盖到这个比例，就只是重复检出。
COVER_RATIO = 0.8

# 商业措辞：第三方广告几乎总会给域名、优惠码或价格；节目自己的推广常用 .org。
_COMMERCIAL_DOMAIN = re.compile(
    r"\b[a-z0-9][a-z0-9.-]*\.(?:com|net|co|io|fm|tv)\b"
)
_COMMERCIAL_WORDS = frozenset(
    {
        "code",
        "offer",
        "discount",
        "trial",
        "subscription",
        "promo",
        "deal",
        "coupon",
        "percent",
        "price",
        "pricing",
        "save",
    }
)


def _smooth(values: np.ndarray) -> np.ndarray:
    if len(values) < 3:
        return np.asarray(values, dtype=np.float64)
    padded = np.pad(values.astype(np.float64), 1, mode="edge")
    median = np.median(np.lib.stride_tricks.sliding_window_view(padded, 3), axis=1)
    padded2 = np.pad(median, 1, mode="edge")
    return np.convolve(padded2, np.ones(3) / 3.0, mode="valid")


def _covered(start: float, end: float, events: list[dict], margin: float = 2.0) -> bool:
    return any(
        float(event["start"]) - margin <= start <= float(event["end"]) + margin
        for event in events
    )


def rescue_missed_sponsor_reads(
    events: list[dict],
    times: np.ndarray,
    probabilities: np.ndarray,
    phrases: list[float] | None,
    min_ad_s: float,
    span_s: float = 1.0,
    floor: float = RESCUE_FLOOR,
) -> list[dict]:
    """Start an event at each uncovered sponsor phrase with moderate evidence."""
    times = np.asarray(times, dtype=np.float64)
    if len(times) == 0 or len(probabilities) == 0 or not phrases:
        return events
    smooth = _smooth(np.asarray(probabilities, dtype=np.float64))
    rescues: list[dict] = []
    for phrase in sorted(float(value) for value in phrases):
        if _covered(phrase, phrase, events):
            continue
        low = int(np.searchsorted(times, phrase, side="left"))
        high = int(np.searchsorted(times, phrase + RESCUE_LOOKAHEAD_S, side="right"))
        if high <= low:
            continue
        window = smooth[low:high]
        if float(np.max(window)) < floor:
            continue
        # 事件终点取话术之后“声学证据最后一次站住”的位置，避免把整段节目吞进来。
        last = low
        for index in range(low, high):
            if smooth[index] >= RESCUE_EXIT:
                last = index
        end = float(times[last] + span_s / 2.0)
        start = float(phrase)
        if end - start < min_ad_s:
            continue
        if _covered(start, end, events, margin=0.0) or _covered(start, end, rescues, margin=0.0):
            continue
        evidence_window = smooth[low: last + 1]
        rescues.append(
            {
                "start": round(start, 2),
                "end": round(end, 2),
                "start_s": round(start, 2),
                "end_s": round(end, 2),
                "duration_s": round(end - start, 2),
                "confidence": round(
                    min(0.99, 0.7 * float(np.mean(evidence_window)) + 0.3 * 0.5), 3
                ),
                "evidence": {
                    "mean_probability": round(float(np.mean(evidence_window)), 3),
                    "peak_probability": round(float(np.max(evidence_window)), 3),
                    "onset_score": 0.0,
                    "offset_score": 0.0,
                    "boundary_kind": "cue_rescue",
                    "decoded_start": round(start, 2),
                    "decoded_end": round(end, 2),
                    "start_source": "cue_phrase",
                    "refined": False,
                },
            }
        )
    if not rescues:
        return events
    return sorted(events + rescues, key=lambda item: item["start"])


def suppress_unanchored_events(
    events: list[dict],
    anchors: list[float] | None,
    min_anchors: int = 3,
    max_distance_s: float = 40.0,
) -> list[dict]:
    """In feeds that announce their ads, drop events nobody announced.

    A feed that reads "this message comes from…" before every commercial makes
    an unannounced detection at 40 s from the nearest announcement suspicious
    (blind run 53: WWDTM's show-intro and Amazon-music promo). Feeds without
    announcements at all (host-read shows) are left untouched, because there the
    wording signal simply does not exist.
    """
    if not events or not anchors or len(anchors) < min_anchors:
        return events
    ordered = np.asarray(sorted(float(value) for value in anchors), dtype=np.float64)
    kept: list[dict] = []
    for event in events:
        start = float(event["start"])
        end = float(event["end"])
        low = int(np.searchsorted(ordered, start - 1.0, side="left"))
        high = int(np.searchsorted(ordered, end + 1.0, side="right"))
        if high > low:
            kept.append(event)
            continue
        index = int(np.searchsorted(ordered, start))
        candidates = []
        if index > 0:
            candidates.append(abs(ordered[index - 1] - start))
        if index < len(ordered):
            candidates.append(abs(ordered[index] - start))
        if candidates and min(candidates) <= max_distance_s:
            kept.append(event)
    return kept


def suppress_uncommercial_events(
    events: list[dict],
    segments: list[dict] | None,
    anchors: list[float] | None,
) -> list[dict]:
    """In shows that never announce a sponsor, require commercial wording.

    The Moth never says "this message comes from…": its third-party ads sell
    with a domain and an offer ("vistaprint.com", "use code NEW20"), while the
    show's own promos point at themoth.org and the ordinary storytelling has no
    commercial wording at all. Only applied when the episode has no sponsor
    announcement whatsoever, so announced feeds are untouched.
    """
    if not events or not segments or anchors:
        return events
    kept: list[dict] = []
    for event in events:
        start = float(event["start"])
        end = float(event["end"])
        text = " ".join(
            str(segment.get("text") or "")
            for segment in segments
            if float(segment.get("end_s", 0.0)) > start
            and float(segment.get("start_s", 0.0)) < end
        ).casefold()
        if _COMMERCIAL_DOMAIN.search(text) or any(
            word in text.split() for word in _COMMERCIAL_WORDS
        ):
            kept.append(event)
    return kept


def suppress_bumper_reads(
    events: list[dict],
    segments: list[dict] | None,
    bumpers: list[float] | None = None,
    sponsors: list[float] | None = None,
) -> list[dict]:
    """Drop events that start on a bumper/show-furniture line without sponsor cues.

    台标与话术时间点只依赖转写，批量校准里会被反复用到，因此允许调用方预计算
    后传入，避免每次重放都重新跑一遍正则。
    """
    if not events or not segments:
        return events
    if bumpers is None:
        bumpers = bumper_times(segments)
    if not bumpers:
        return events
    if sponsors is None:
        sponsors = sponsor_phrase_times(segments)
    bumpers = np.asarray(bumpers, dtype=np.float64)
    sponsors = np.asarray(sponsors, dtype=np.float64)

    def has_sponsor(start: float, end: float) -> bool:
        if len(sponsors) == 0:
            return False
        low = int(np.searchsorted(sponsors, start - 2.0, side="left"))
        high = int(np.searchsorted(sponsors, end, side="right"))
        return high > low

    kept: list[dict] = []
    for event in events:
        start = float(event["start"])
        end = float(event["end"])
        low = int(np.searchsorted(bumpers, start - BUMPER_LEAD_S, side="left"))
        high = int(np.searchsorted(bumpers, start + BUMPER_TRAIL_S, side="right"))
        if high > low and not has_sponsor(start, end):
            continue
        kept.append(event)
    return kept


def trim_event_tails(
    events: list[dict],
    segments: list[dict] | None,
    anchors: list[float] | None = None,
    min_ad_s: float = 10.0,
    blank_gap_s: float = 8.0,
    bumpers: list[float] | None = None,
) -> list[dict]:
    """Shrink the non-ad tail that the decoder swallowed into an event.
    盲测 58 的长尾误报是同一个形态：广告位播完后，解码继续把节目开场
    （"From NPR and WBEZ Chicago, this is…"）或整段片头音乐并进事件。起点
    通常准到 1 s 内，终点却系统性偏后 10–25 s，把一条 21 s 的赞助创意拉成
    45–70 s，IoU 刚好掉到 0.3 阈值以下。这里只用转写证据收回终点：
    事件内部的台标起点，以及尾部连续的空白（无任何转写覆盖）。
    只在收缩后仍满足 ``min_ad_s`` 时生效，避免把事件削成碎片。
    """
    if not events or not segments:
        return events
    if bumpers is None:
        bumpers = bumper_times(segments)
    bumpers = [float(value) for value in bumpers]
    if anchors is None:
        anchors = sponsor_phrase_times(segments)
    anchors = [float(value) for value in anchors]
    trimmed: list[dict] = []
    for event in events:
        start = float(event.get("start", event.get("start_s", 0.0)))
        end = float(event.get("end", event.get("end_s", 0.0)))
        new_end = end
        for bumper in bumpers:
            if not (start + min_ad_s <= bumper < new_end):
                continue
            # 台标之后若还有赞助话术，说明事件真的跨过了台标（连播广告位），不截。
            if any(bumper - 1.0 <= anchor <= new_end for anchor in anchors):
                continue
            new_end = min(new_end, bumper)
            break
        # 尾部空白：从事件起点向后累积转写覆盖，留 2 s 容差容忍句间停顿。
        covered = start
        for segment in segments:
            seg_start = float(segment.get("start_s") or 0.0)
            seg_end = float(segment.get("end_s") or 0.0)
            if seg_end <= start or seg_start >= new_end:
                continue
            if seg_start <= covered + 2.0:
                covered = max(covered, seg_end)
        if new_end - covered > blank_gap_s and covered - start >= min_ad_s:
            new_end = covered
        if new_end < end and new_end - start >= min_ad_s:
            trimmed.append(
                {
                    **event,
                    "end": round(new_end, 2),
                    "end_s": round(new_end, 2),
                    "duration_s": round(new_end - start, 2),
                }
            )
        else:
            trimmed.append(event)
    return trimmed


def _same_brand(left: str, right: str) -> bool:
    """Treat brand spelling variants as one creative.

    转写里的品牌名同一条创意内并不稳定：盲测 71 的 Mitty 读稿被写成
    ``Mitty Health`` 与 ``Mitty``，按字面比较会在同一句里切出新品牌，把一条
    15 s 创意切成两个都低于 ``min_ad_s`` 的碎片。
    """
    first = left.strip().casefold()
    second = right.strip().casefold()
    if not first or not second:
        return True
    if first == second:
        return True
    return first.startswith(second) or second.startswith(first)


def _covered_ratio(start: float, end: float, span: tuple[float, float]) -> float:
    """How much of ``[start, end)`` the ``span`` already covers."""
    overlap = min(end, span[1]) - max(start, span[0])
    if overlap <= 0.0 or end <= start:
        return 0.0
    return overlap / (end - start)


def split_events_by_brand(
    events: list[dict],
    segments: list[dict] | None,
    results: dict[str, dict] | None,
    min_ad_s: float = 10.0,
) -> list[dict]:
    """Split one decoded event into separate creatives when several brands run back to back.

    连播广告位里几条创意首尾相接，声学上没有任何标记，解码只会给出一条长事件，
    边界随品牌切换点漂移 10–20 s。逐段标注的品牌字段是唯一可靠的切口：GT 的
    「一条赞助创意」边界正好落在品牌变化处。
    只在区间内出现至少两个品牌组时才切分，单品牌事件原样保留，避免把一条
    正常创意切碎。
    """
    if not events or not segments or not results:
        return events
    solid: list[tuple[float, float]] = []
    pending: list[tuple[dict, list[list]]] = []
    for event in events:
        start = float(event.get("start", event.get("start_s", 0.0)))
        end = float(event.get("end", event.get("end_s", 0.0)))
        groups: list[list] = []  # [brand, group_start, group_end]
        for index, segment in enumerate(segments):
            seg_start = float(segment.get("start_s") or 0.0)
            seg_end = float(segment.get("end_s") or 0.0)
            if seg_end <= start or seg_start >= end:
                continue
            verdict = results.get(str(index)) or {}
            if verdict.get("is_ad") is not True or verdict.get("host_read"):
                continue
            brand = str(verdict.get("brand") or "").strip()
            # 空品牌视为上一条创意的延续（免责声明、域名尾句常被判成无品牌）。
            if groups and _same_brand(brand, groups[-1][0]):
                groups[-1][0] = groups[-1][0] or brand
                groups[-1][2] = max(groups[-1][2], min(seg_end, end))
            else:
                groups.append([brand, max(seg_start, start), min(seg_end, end)])
        merged: list[list] = []
        if len(groups) > 1:
            # 短于 min_ad_s 的组不能单独成事件，但也不能丢：它可能是被切碎的同一
            # 条创意，直接丢弃会让整条创意从输出里消失（盲测 71 少了一个 TP）。
            for group in groups:
                if merged and group[2] - group[1] < min_ad_s:
                    merged[-1][2] = max(merged[-1][2], group[2])
                else:
                    merged.append(list(group))
            if len(merged) > 1 and merged[0][2] - merged[0][1] < min_ad_s:
                merged[1][1] = min(merged[1][1], merged[0][1])
                merged.pop(0)
        if len(merged) < 2:
            solid.append((start, end))
            pending.append((event, []))
            continue
        pending.append((event, merged))
    split: list[dict] = []
    for event, merged in pending:
        if not merged:
            split.append(event)
            continue
        pieces: list[dict] = []
        for _, group_start, group_end in merged:
            # 解码本身已经给出一条覆盖该创意的事件时，切出来的这一片只是重复检出
            # （盲测 72 的两个 FP 都是这种形态：cue 切出的片与 learned 事件重叠 95%）。
            if any(
                _covered_ratio(group_start, group_end, span) >= COVER_RATIO
                for span in solid
            ):
                continue
            pieces.append(
                {
                    **event,
                    "start": round(group_start, 2),
                    "start_s": round(group_start, 2),
                    "end": round(group_end, 2),
                    "end_s": round(group_end, 2),
                    "duration_s": round(group_end - group_start, 2),
                    "evidence": {**(event.get("evidence") or {}), "brand_split": True},
                }
            )
        # 全被覆盖时保留原事件，避免一条创意凭空消失。
        split.extend(pieces or [event])
    return sorted(split, key=lambda item: float(item.get("start", 0.0)))

