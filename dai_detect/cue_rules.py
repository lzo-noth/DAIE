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
