from __future__ import annotations

import unittest

import numpy as np

from dai_detect.cue_rules import (
    dedupe_overlapping_events,
    rescue_missed_sponsor_reads,
    split_events_at_sponsor_phrases,
    suppress_bumper_reads,
)
from dai_detect.speech_cues import bumper_times, sponsor_phrase_times


def _segments(*items: tuple[float, float, str]) -> list[dict]:
    return [{"start_s": start, "end_s": end, "text": text} for start, end, text in items]


def _event(start: float, end: float) -> dict:
    return {
        "start": start,
        "end": end,
        "start_s": start,
        "end_s": end,
        "duration_s": end - start,
        "confidence": 0.7,
        "evidence": {},
    }


class SponsorPhraseTest(unittest.TestCase):
    def test_only_explicit_announcements_anchor(self) -> None:
        segments = _segments(
            (10.0, 14.0, "This message comes from Squarespace."),
            (100.0, 104.0, "Then go to the website and sign up."),
        )
        anchors = sponsor_phrase_times(segments)
        self.assertEqual(len(anchors), 1)
        self.assertAlmostEqual(anchors[0], 12.0, delta=1.0)

    def test_bumper_lines_are_detected(self) -> None:
        segments = _segments(
            (5.0, 9.0, "We'll be back in a minute with more of the show."),
            (30.0, 34.0, "From NPR and WBEZ Chicago, this is the news quiz."),
        )
        self.assertEqual(len(bumper_times(segments)), 2)


class RescueRuleTest(unittest.TestCase):
    def _sequence(self, peak_at: float, length_s: float = 60.0, hop: float = 0.5):
        times = np.arange(0.0, length_s, hop)
        probabilities = np.full(len(times), 0.05)
        low = int(np.searchsorted(times, peak_at))
        high = int(np.searchsorted(times, peak_at + 20.0))
        probabilities[low:high] = 0.55
        return times, probabilities

    def test_uncovered_phrase_with_moderate_evidence_becomes_an_event(self) -> None:
        times, probabilities = self._sequence(30.0)
        events = rescue_missed_sponsor_reads(
            [], times, probabilities, [30.0], min_ad_s=10.0
        )
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["start"], 30.0, places=2)
        self.assertGreaterEqual(events[0]["duration_s"], 10.0)
        self.assertEqual(events[0]["evidence"]["boundary_kind"], "cue_rescue")

    def test_covered_phrase_is_not_rescued_twice(self) -> None:
        times, probabilities = self._sequence(30.0)
        events = [_event(25.0, 55.0)]
        rescued = rescue_missed_sponsor_reads(
            events, times, probabilities, [30.0], min_ad_s=10.0
        )
        self.assertEqual(len(rescued), 1)

    def test_weak_evidence_is_not_promoted(self) -> None:
        times = np.arange(0.0, 60.0, 0.5)
        probabilities = np.full(len(times), 0.10)
        events = rescue_missed_sponsor_reads(
            [], times, probabilities, [30.0], min_ad_s=10.0
        )
        self.assertEqual(events, [])


class PhraseSplitTest(unittest.TestCase):
    def test_inner_announcements_split_a_merged_pod(self) -> None:
        events = [_event(100.0, 170.0)]
        pieces = split_events_at_sponsor_phrases(events, [130.0, 150.0], min_ad_s=10.0)
        self.assertEqual([(p["start"], p["end"]) for p in pieces], [(100.0, 130.0), (130.0, 150.0), (150.0, 170.0)])
        self.assertEqual(pieces[1]["evidence"]["boundary_kind"], "cue_split")

    def test_announcements_too_close_to_the_edges_are_ignored(self) -> None:
        events = [_event(100.0, 130.0)]
        pieces = split_events_at_sponsor_phrases(events, [104.0, 127.0], min_ad_s=10.0)
        self.assertEqual(len(pieces), 1)

    def test_tail_announcement_rescues_the_rest_of_the_read(self) -> None:
        # 事件在尾部被解码器过早截断：兜底事件应从锚点起接管后半段。
        times = np.arange(0.0, 120.0, 0.5)
        probabilities = np.full(len(times), 0.05)
        probabilities[int(np.searchsorted(times, 82.0)):int(np.searchsorted(times, 96.0))] = 0.55
        events = [_event(80.0, 86.0)]
        rescued = rescue_missed_sponsor_reads(
            events, times, probabilities, [82.0], min_ad_s=10.0
        )
        self.assertEqual(len(rescued), 1)
        self.assertAlmostEqual(rescued[0]["start"], 82.0, places=2)
        self.assertGreater(rescued[0]["end"], 90.0)


class DedupeTest(unittest.TestCase):
    def test_contained_duplicate_is_dropped(self) -> None:
        events = [_event(0.0, 50.0), _event(10.0, 40.0)]
        kept = dedupe_overlapping_events(events, min_ad_s=10.0)
        self.assertEqual([(e["start"], e["end"]) for e in kept], [(0.0, 50.0)])

    def test_partial_overlap_is_trimmed_to_the_later_event(self) -> None:
        events = [_event(0.0, 30.0), _event(20.0, 50.0)]
        kept = dedupe_overlapping_events(events, min_ad_s=10.0)
        self.assertEqual([(e["start"], e["end"]) for e in kept], [(0.0, 20.0), (20.0, 50.0)])

    def test_short_leftover_is_replaced_by_the_specific_event(self) -> None:
        events = [_event(0.0, 12.0), _event(8.0, 40.0)]
        kept = dedupe_overlapping_events(events, min_ad_s=10.0)
        self.assertEqual([(e["start"], e["end"]) for e in kept], [(8.0, 40.0)])


class BumperSuppressionTest(unittest.TestCase):
    def test_bumper_start_without_sponsor_cue_is_dropped(self) -> None:
        segments = _segments((100.0, 104.0, "We'll be back in a minute."))
        events = [_event(100.0, 130.0)]
        self.assertEqual(suppress_bumper_reads(events, segments), [])

    def test_sponsor_read_is_kept_even_near_a_bumper(self) -> None:
        segments = _segments(
            (100.0, 104.0, "We'll be back in a minute."),
            (112.0, 116.0, "This message comes from Squarespace."),
        )
        events = [_event(100.0, 130.0)]
        kept = suppress_bumper_reads(events, segments)
        self.assertEqual(len(kept), 1)

    def test_event_far_from_any_bumper_is_kept(self) -> None:
        segments = _segments((10.0, 14.0, "We'll be back in a minute."))
        events = [_event(100.0, 130.0)]
        self.assertEqual(len(suppress_bumper_reads(events, segments)), 1)


if __name__ == "__main__":
    unittest.main()
