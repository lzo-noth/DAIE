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

import numpy as np

from .speech_cues import bumper_times, sponsor_phrase_times

# 兜底召回只要求“中等偏上”的声学证据：话术本身已经是强证据，宁可放宽一点。
RESCUE_FLOOR = 0.35
RESCUE_EXIT = 0.30
RESCUE_LOOKAHEAD_S = 30.0
# 抑制前要求事件内部没有任何赞助商话术；台标事件里通常也不会出现。
BUMPER_LEAD_S = 1.5
BUMPER_TRAIL_S = 6.0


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


def _covered_fully(start: float, events: list[dict], min_ad_s: float) -> bool:
    """A phrase is only covered if the event still has room for a whole read."""
    return any(
        float(event["start"]) - 2.0 <= start <= float(event["end"]) - min_ad_s
        for event in events
    )


def split_events_at_sponsor_phrases(
    events: list[dict],
    phrases: list[float] | None,
    min_ad_s: float,
) -> list[dict]:
    """Cut an event at each sponsor announcement inside it.

    Blind run 51 still missed four WWDTM creatives that sat inside a 48–73 s
    decoded block: every one of them begins with "this message comes from…".
    Phrase splitting at decode time only fires when the cut leaves at least
    ``min_ad_s`` on both sides of the *decoded* bounds, so pods whose first read
    starts late stayed merged.
    """
    if not events or not phrases:
        return events
    anchors = sorted(float(value) for value in phrases)
    pieces: list[dict] = []
    for event in events:
        start = float(event["start"])
        end = float(event["end"])
        if end - start <= min_ad_s:
            pieces.append(event)
            continue
        low = int(np.searchsorted(anchors, start, side="right"))
        high = int(np.searchsorted(anchors, end, side="left"))
        cuts: list[float] = []
        for anchor in anchors[low:high]:
            # 已经贴着事件端点的锚点不切：兜底事件本身就是从这里起的，
            # 再切只会切出重复碎片。
            if anchor - start < 1.0 or end - anchor < 1.0:
                continue
            previous = cuts[-1] if cuts else start
            if anchor - previous >= min_ad_s and end - anchor >= min_ad_s:
                cuts.append(anchor)
        if not cuts:
            pieces.append(event)
            continue
        bounds = [start] + cuts + [end]
        for index in range(len(bounds) - 1):
            piece_start, piece_end = bounds[index], bounds[index + 1]
            piece = {
                **event,
                "start": round(piece_start, 2),
                "end": round(piece_end, 2),
                "start_s": round(piece_start, 2),
                "end_s": round(piece_end, 2),
                "duration_s": round(piece_end - piece_start, 2),
                "evidence": {
                    **(event.get("evidence") or {}),
                    "boundary_kind": "cue_split",
                    "decoded_start": round(start, 2),
                    "decoded_end": round(end, 2),
                },
            }
            pieces.append(piece)
    return sorted(pieces, key=lambda item: item["start"])


def rescue_missed_sponsor_reads(
    events: list[dict],
    times: np.ndarray,
    probabilities: np.ndarray,
    phrases: list[float] | None,
    min_ad_s: float,
    span_s: float = 1.0,
) -> list[dict]:
    """Start an event at each uncovered sponsor phrase with moderate evidence."""
    times = np.asarray(times, dtype=np.float64)
    if len(times) == 0 or len(probabilities) == 0 or not phrases:
        return events
    smooth = _smooth(np.asarray(probabilities, dtype=np.float64))
    rescues: list[dict] = []
    for phrase in sorted(float(value) for value in phrases):
        if _covered_fully(phrase, events, min_ad_s):
            continue
        low = int(np.searchsorted(times, phrase, side="left"))
        high = int(np.searchsorted(times, phrase + RESCUE_LOOKAHEAD_S, side="right"))
        if high <= low:
            continue
        window = smooth[low:high]
        if float(np.max(window)) < RESCUE_FLOOR:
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
        # 锚点落在一条更长事件的尾部时，兜底事件才是这段口播的真实区间：
        # 把旧事件截到锚点，否则同一条广告会被两条预测分别覆盖。
        trimmed: list[dict] = []
        for event in events:
            event_start = float(event["start"])
            event_end = float(event["end"])
            if event_end <= start + 1e-6 or event_start >= end - 1e-6:
                trimmed.append(event)
                continue
            if event_start < start - 1e-6:
                if start - event_start >= min_ad_s:
                    trimmed.append(
                        {
                            **event,
                            "end": round(start, 2),
                            "end_s": round(start, 2),
                            "duration_s": round(start - event_start, 2),
                        }
                    )
            # 完全落在兜底区间里的旧事件被这条口播吸收，不再单独计数。
        events = trimmed
        if _covered(start, end, rescues, margin=0.0):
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


def dedupe_overlapping_events(events: list[dict], min_ad_s: float) -> list[dict]:
    """Collapse duplicate coverage produced by split/rescue composition.

    Splitting a block and rescuing its tail can leave two events describing the
    same read. Keep the later, more specific one and trim the earlier overlap;
    drop whatever falls below the minimum ad duration.
    """
    if len(events) < 2:
        return events
    ordered = sorted(events, key=lambda item: (item["start"], -item["end"]))
    kept: list[dict] = []
    for event in ordered:
        if not kept:
            kept.append(dict(event))
            continue
        previous = kept[-1]
        if event["start"] >= previous["end"] - 1.0:
            kept.append(dict(event))
            continue
        if event["end"] <= previous["end"] + 1.0:
            continue  # 完全被前一条覆盖
        trimmed_end = round(event["start"], 2)
        if trimmed_end - previous["start"] >= min_ad_s:
            previous["end"] = trimmed_end
            previous["end_s"] = trimmed_end
            previous["duration_s"] = round(trimmed_end - previous["start"], 2)
            kept.append(dict(event))
        else:
            kept[-1] = dict(event)
    return kept


def suppress_bumper_reads(events: list[dict], segments: list[dict] | None) -> list[dict]:
    """Drop events that start on a bumper/show-furniture line without sponsor cues."""
    if not events or not segments:
        return events
    bumpers = bumper_times(segments)
    if not bumpers:
        return events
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
