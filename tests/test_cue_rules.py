from __future__ import annotations

import unittest

import numpy as np

from dai_detect.cue_rules import (
    rescue_missed_sponsor_reads,
    split_events_by_brand,
    suppress_bumper_reads,
    suppress_uncommercial_events,
    suppress_unanchored_events,
    trim_event_tails,
)
from dai_detect.speech_cues import (
    bumper_times,
    repeated_phrase_times,
    sponsor_phrase_times,
)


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

    def test_show_promos_count_as_bumpers(self) -> None:
        sponsor_free = _segments(
            (10.0, 16.0, "Listen to Wait Wait Don't Tell Me, sponsor free with Amazon Music.")
        )
        self.assertGreaterEqual(len(bumper_times(sponsor_free)), 1)
        npr_plus = _segments((40.0, 46.0, "Get NPR Plus at plus dot npr dot org."))
        self.assertEqual(len(bumper_times(npr_plus)), 1)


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

    def test_a_stricter_floor_blocks_borderline_evidence(self) -> None:
        times = np.arange(0.0, 60.0, 0.5)
        probabilities = np.full(len(times), 0.40)
        self.assertEqual(
            rescue_missed_sponsor_reads([], times, probabilities, [30.0], min_ad_s=10.0, floor=0.45),
            [],
        )
        self.assertEqual(
            len(rescue_missed_sponsor_reads([], times, probabilities, [30.0], min_ad_s=10.0, floor=0.35)),
            1,
        )


class UnanchoredSuppressionTest(unittest.TestCase):
    def test_far_event_is_dropped_in_a_feed_that_announces_ads(self) -> None:
        anchors = [10.0, 200.0, 400.0]
        events = [_event(500.0, 520.0)]
        self.assertEqual(suppress_unanchored_events(events, anchors), [])

    def test_event_near_an_announcement_is_kept(self) -> None:
        anchors = [10.0, 200.0, 400.0]
        events = [_event(228.0, 250.0)]
        self.assertEqual(len(suppress_unanchored_events(events, anchors)), 1)

    def test_feed_without_announcements_is_left_alone(self) -> None:
        events = [_event(500.0, 520.0)]
        self.assertEqual(len(suppress_unanchored_events(events, [])), 1)
        self.assertEqual(len(suppress_unanchored_events(events, [10.0, 20.0])), 1)

    def test_event_containing_an_announcement_is_kept(self) -> None:
        anchors = [10.0, 200.0, 400.0]
        events = [_event(190.0, 220.0)]
        self.assertEqual(len(suppress_unanchored_events(events, anchors)), 1)


class RepeatedCopyTest(unittest.TestCase):
    AD = (
        "verizon knows that holiday math can be complicated okay let us see "
        "we got the four kids four gifts each six teacher gifts"
    )

    def test_copy_read_three_times_anchors_each_read(self) -> None:
        segments = _segments(
            (100.0, 110.0, "and then the show went on with an interview about town life today"),
            (300.0, 310.0, self.AD),
            (900.0, 910.0, self.AD),
            (1500.0, 1510.0, self.AD),
        )
        anchors = repeated_phrase_times(segments)
        self.assertEqual(len(anchors), 3)
        self.assertAlmostEqual(anchors[0], 300.0, delta=1.0)
        self.assertAlmostEqual(anchors[2], 1500.0, delta=1.0)

    def test_copy_read_twice_is_not_repeated_enough(self) -> None:
        segments = _segments((300.0, 310.0, self.AD), (900.0, 910.0, self.AD))
        self.assertEqual(repeated_phrase_times(segments), [])


class UncommercialSuppressionTest(unittest.TestCase):
    def test_storytelling_without_commercial_cues_is_dropped(self) -> None:
        segments = _segments((100.0, 130.0, "After wildfire comes new growth. After someone dies, we sit shiva."))
        events = [_event(100.0, 130.0)]
        self.assertEqual(suppress_uncommercial_events(events, segments, []), [])

    def test_ad_with_commercial_domain_is_kept(self) -> None:
        segments = _segments((100.0, 130.0, "Use code NEW20 at vistaprint.com for 20% off."))
        events = [_event(100.0, 130.0)]
        self.assertEqual(len(suppress_uncommercial_events(events, segments, [])), 1)

    def test_show_own_org_promo_is_dropped(self) -> None:
        segments = _segments((100.0, 130.0, "To see photos of Lori, go to themoth.org."))
        events = [_event(100.0, 130.0)]
        self.assertEqual(suppress_uncommercial_events(events, segments, []), [])

    def test_announced_feed_is_untouched(self) -> None:
        segments = _segments((100.0, 130.0, "We all die. No matter your religion."))
        events = [_event(100.0, 130.0)]
        self.assertEqual(len(suppress_uncommercial_events(events, segments, [10.0])), 1)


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

    def test_event_starting_just_after_a_bumper_is_dropped(self) -> None:
        # 台标一句话还没播完，解码器就已经起事件；3 s 的前瞻要能覆盖。
        segments = _segments((96.0, 104.0, "From NPR and WBEZ Chicago, this is the news quiz."))
        events = [_event(99.0, 125.0)]
        self.assertEqual(suppress_bumper_reads(events, segments), [])

    def test_event_far_from_any_bumper_is_kept(self) -> None:
        segments = _segments((10.0, 14.0, "We'll be back in a minute."))
        events = [_event(100.0, 130.0)]
        self.assertEqual(len(suppress_bumper_reads(events, segments)), 1)


class TailTrimTest(unittest.TestCase):
    def test_event_is_cut_at_an_internal_bumper(self) -> None:
        segments = _segments(
            (760.0, 781.5, "This message comes from WISE, the smart way to manage your money."),
            (781.5, 803.0, "Support comes from our lead sponsor, Viking."),
            (803.0, 813.0, "From NPR and WBEZ Chicago, this is Wait, Wait, Don't Tell Me."),
        )
        events = [_event(758.2, 830.7)]
        trimmed = trim_event_tails(events, segments, [760.5, 782.0])
        self.assertEqual(len(trimmed), 1)
        self.assertAlmostEqual(trimmed[0]["end_s"], 803.0, delta=1.0)

    def test_blank_tail_is_removed(self) -> None:
        segments = _segments((818.3, 839.2, "Try it now on Carvana.com."))
        events = [_event(818.3, 866.1)]
        trimmed = trim_event_tails(events, segments, [826.5])
        self.assertAlmostEqual(trimmed[0]["end_s"], 839.2, delta=0.1)

    def test_bumper_with_a_later_sponsor_anchor_is_kept(self) -> None:
        # 连播广告位可以跨台标：台标之后还有赞助话术时不截断。
        segments = _segments(
            (800.0, 806.0, "We'll be back in a minute."),
            (820.0, 824.0, "This message comes from Squarespace."),
        )
        events = [_event(760.0, 850.0)]
        trimmed = trim_event_tails(events, segments, [820.0])
        self.assertAlmostEqual(trimmed[0]["end_s"], 850.0, delta=0.1)

    def test_bumper_too_close_to_start_is_ignored(self) -> None:
        segments = _segments((100.0, 106.0, "From NPR and WBEZ Chicago, this is the news quiz."))
        events = [_event(100.0, 118.0)]
        trimmed = trim_event_tails(events, segments, [])
        self.assertAlmostEqual(trimmed[0]["end_s"], 118.0, delta=0.1)


class BrandSplitTest(unittest.TestCase):
    def _results(self, *brands: str) -> dict[str, dict]:
        return {
            str(index): {"is_ad": True, "host_read": False, "brand": brand}
            for index, brand in enumerate(brands)
        }

    def test_back_to_back_creatives_are_split(self) -> None:
        segments = _segments(
            (1914.5, 1927.8, "This podcast is supported by Carvana."),
            (1927.8, 1958.0, "This message comes from Jerry."),
        )
        events = [_event(1915.7, 1946.0)]
        split = split_events_by_brand(events, segments, self._results("Carvana", "Jerry"))
        self.assertEqual(
            [(event["start_s"], event["end_s"]) for event in split],
            [(1915.7, 1927.8), (1927.8, 1946.0)],
        )

    def test_single_brand_event_is_untouched(self) -> None:
        segments = _segments(
            (100.0, 110.0, "This message comes from Angie."),
            (110.0, 120.0, "Angie has been helping homeowners."),
        )
        events = [_event(100.0, 120.0)]
        split = split_events_by_brand(events, segments, self._results("Angie", "Angie"))
        self.assertEqual([(e["start_s"], e["end_s"]) for e in split], [(100.0, 120.0)])

    def test_empty_brand_continues_the_previous_creative(self) -> None:
        segments = _segments(
            (100.0, 110.0, "This message comes from BetterHelp."),
            (110.0, 118.0, "Cost and coverage may vary."),
        )
        events = [_event(100.0, 118.0)]
        split = split_events_by_brand(events, segments, self._results("BetterHelp", ""))
        self.assertEqual([(e["start_s"], e["end_s"]) for e in split], [(100.0, 118.0)])

    def test_short_fragment_is_merged_back(self) -> None:
        # 4 s 的尾段不够 min_ad_s，不能单独成事件，但也不能丢：并回前一段。
        segments = _segments(
            (100.0, 130.0, "This message comes from Jerry."),
            (130.0, 134.0, "This message comes from Angie."),
        )
        events = [_event(100.0, 134.0)]
        split = split_events_by_brand(events, segments, self._results("Jerry", "Angie"))
        self.assertEqual([(e["start_s"], e["end_s"]) for e in split], [(100.0, 134.0)])

    def test_brand_spelling_variants_stay_one_creative(self) -> None:
        # 盲测 71 的 Mitty 读稿被转写写成 "Mitty Health" 与 "Mitty"，
        # 按字面比较会把一条 15 s 创意切成两个碎片并全部丢弃。
        segments = _segments(
            (1935.8, 1941.4, "This message comes from Mitty Health."),
            (1941.4, 1954.9, "Mitty is changing that with virtual care."),
        )
        events = [_event(1936.5, 1951.3)]
        split = split_events_by_brand(
            events, segments, self._results("Mitty Health", "Mitty")
        )
        self.assertEqual([(e["start_s"], e["end_s"]) for e in split], [(1936.5, 1951.3)])

    def test_piece_covered_by_another_event_is_dropped(self) -> None:
        # 盲测 72：cue 切出的 Jerry 片段与 learned 事件重叠 95%，两者只能留一条。
        segments = _segments(
            (1914.5, 1927.8, "This podcast is supported by Carvana."),
            (1927.8, 1946.0, "This message comes from Jerry."),
        )
        events = [_event(1915.7, 1946.0), _event(1928.6, 1958.7)]
        split = split_events_by_brand(events, segments, self._results("Carvana", "Jerry"))
        self.assertEqual(
            [(event["start_s"], event["end_s"]) for event in split],
            [(1915.7, 1927.8), (1928.6, 1958.7)],
        )

    def test_missing_results_leave_events_alone(self) -> None:
        segments = _segments((100.0, 120.0, "anything"))
        events = [_event(100.0, 120.0)]
        self.assertEqual(split_events_by_brand(events, segments, None), events)


if __name__ == "__main__":
    unittest.main()
