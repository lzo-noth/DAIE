from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts import blind_test_batch
from scripts.apply_review_decisions import derive_ads
from scripts.blind_test import _identity_checks, _independence_check, _scope_ground_truth, _verify_human_labels
from dai_detect.feed_identity import canonical_feed_key
from scripts.merge_release_shards import _merge_jsonl
from scripts.review_ad_boundaries import _review_style, apply_review, build_worklist
from scripts.verify_release_coverage import verify
from scripts.publish_annotation_data import main as publish_main

SEGMENTS = [
    {"start_s": 10.0, "end_s": 14.0},
    {"start_s": 14.0, "end_s": 18.0},
    {"start_s": 26.0, "end_s": 30.0},
    {"start_s": 30.0, "end_s": 34.0},
]


def _results(**overrides: dict) -> dict[str, dict]:
    base = {
        "0": {"is_ad": True, "ad_type": "third_party_ad", "confidence": 0.9, "host_read": True},
        "1": {"is_ad": True, "ad_type": "third_party_ad", "confidence": 0.9, "host_read": True},
        "2": {"is_ad": True, "ad_type": "third_party_ad", "confidence": 0.9, "host_read": False},
        "3": {"is_ad": True, "ad_type": "third_party_ad", "confidence": 0.9, "host_read": False},
    }
    base.update(overrides)
    return base


class HostReadPolicyTest(unittest.TestCase):
    def test_rebuild_drops_host_read_ads(self) -> None:
        ads = derive_ads(SEGMENTS, _results(), {"ignore_host_read": True}, [])
        self.assertEqual(len(ads), 1)
        self.assertEqual((ads[0]["start_s"], ads[0]["end_s"]), (26.0, 34.0))

    def test_rebuild_keeps_host_read_when_policy_allows(self) -> None:
        ads = derive_ads(SEGMENTS, _results(), {"ignore_host_read": False}, [])
        self.assertEqual(len(ads), 2)

    def test_rebuild_marks_produced_and_host_read_styles(self) -> None:
        ads = derive_ads(SEGMENTS, _results(), {"ignore_host_read": False}, [])
        self.assertEqual(
            [ad["ad_production_style"] for ad in ads], ["host_read", "produced"]
        )

    def test_rebuild_marks_produced_when_host_read_is_ignored(self) -> None:
        ads = derive_ads(SEGMENTS, _results(), {"ignore_host_read": True}, [])
        self.assertEqual([ad["ad_production_style"] for ad in ads], ["produced"])

    def test_self_promo_and_brand_mentions_are_not_ads(self) -> None:
        results = _results(
            **{
                "2": {"is_ad": True, "ad_type": "self_promo", "confidence": 0.9},
                "3": {"is_ad": False, "ad_type": "content", "confidence": 0.1},
            }
        )
        ads = derive_ads(SEGMENTS, results, {"ignore_host_read": True}, [])
        self.assertEqual(ads, [])


class ReviewStyleTest(unittest.TestCase):
    def _row(self) -> dict:
        return {
            "ads": [
                {
                    "start_s": 100.0,
                    "end_s": 130.0,
                    "ad_production_style": "produced",
                }
            ]
        }

    def test_review_inherits_candidate_style(self) -> None:
        self.assertEqual(
            _review_style({"start_s": 101.0, "end_s": 129.0}, self._row()),
            "produced",
        )

    def test_explicit_review_style_wins(self) -> None:
        self.assertEqual(
            _review_style(
                {
                    "start_s": 101.0,
                    "end_s": 129.0,
                    "ad_production_style": "host_read",
                },
                self._row(),
            ),
            "host_read",
        )

    def test_non_overlapping_review_does_not_invent_style(self) -> None:
        self.assertEqual(
            _review_style({"start_s": 500.0, "end_s": 530.0}, self._row()),
            "unknown",
        )


class BatchCommandTest(unittest.TestCase):
    def _args(self, allow_nonhuman: bool) -> SimpleNamespace:
        return SimpleNamespace(
            max_fp_per_hour=15.0,
            min_ad=10.0,
            target_scope="produced",
            model=None,
            boundary_model=None,
            require_models=False,
            require_calibrated_models=False,
            require_independent_test=False,
            allow_training_overlap=False,
            allow_audio_mismatch=False,
            allow_nonhuman_ground_truth=allow_nonhuman,
        )

    def _command(self, allow_nonhuman: bool) -> list[str]:
        captured: list[str] = []

        class Stop(Exception):
            pass

        def fake_run(command, capture_output, text):
            captured.extend(command)
            raise Stop()

        row = {"ground_truth": "gt.json", "audio": "audio.mp3", "feed": "Feed"}
        with mock.patch.object(blind_test_batch.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(Stop):
                blind_test_batch._run_row(row, self._args(allow_nonhuman), Path(tempfile.mkdtemp()))
        return captured

    def test_diagnostic_batch_forwards_ground_truth_waiver(self) -> None:
        command = self._command(True)
        self.assertIn("--allow-unverified-ground-truth", command)
        self.assertEqual(command[command.index("--target-scope") + 1], "produced")

    def test_strict_batch_keeps_the_gate(self) -> None:
        self.assertNotIn("--allow-unverified-ground-truth", self._command(False))


class ShortAdScopeTest(unittest.TestCase):
    def test_short_ground_truth_ads_are_excluded(self) -> None:
        ads = [
            {"start_s": 10.0, "end_s": 20.0, "ad_production_style": "produced"},
            {"start_s": 30.0, "end_s": 32.7},
            {"start_s": 40.0, "end_s": 70.0, "ad_production_style": "host_read"},
        ]
        kept, excluded, ignored, host_read = _scope_ground_truth(ads, 10.0, "produced")
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(excluded), 2)
        # 被排除的短广告缺少制作风格标注，评测时按屏蔽区间处理。
        self.assertEqual(len(ignored), 1)
        # 主播口播是另一种明确的非目标类型，检出它单独计数而不是误报。
        self.assertEqual(len(host_read), 1)


class HumanLabelGateTest(unittest.TestCase):
    def test_unverified_human_claim_is_downgraded(self) -> None:
        ads = [{"start_s": 10.0, "end_s": 20.0, "label_method": "", "start_verified": None}]
        source, problems = _verify_human_labels(ads, "human")
        self.assertEqual(source, "unverified")
        self.assertTrue(problems)

    def test_verified_human_claim_is_kept(self) -> None:
        ads = [
            {
                "start_s": 10.0,
                "end_s": 20.0,
                "label_method": "human_audio_review",
                "start_verified": True,
                "end_verified": True,
            }
        ]
        review = {
            "reviewer": "alice",
            "reviewed_at": "2026-11-09T00:00:00",
            "listened": True,
            "source_sha256": "s" * 64,
            "no_ads_confirmed": False,
        }
        source, problems = _verify_human_labels(ads, "human", review)
        self.assertEqual(source, "human")
        self.assertEqual(problems, [])

    def test_empty_ground_truth_needs_whole_episode_confirmation(self) -> None:
        review = {"listened": True, "reviewer": "", "reviewed_at": ""}
        source, problems = _verify_human_labels([], "human", review)
        self.assertEqual(source, "unverified")
        self.assertTrue(any("no_ads_confirmed" in problem for problem in problems))
        self.assertTrue(any("reviewer" in problem for problem in problems))
        self.assertTrue(any("reviewed_at" in problem for problem in problems))


class MergePriorityTest(unittest.TestCase):
    def _write(self, directory: Path, rows: list[dict]) -> Path:
        path = directory / "annotations.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        return path

    def test_success_outranks_stale_error_regardless_of_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            failed = {"feed": "A", "episode": "1", "ads": [], "llm_error": "429"}
            success = {"feed": "A", "episode": "1", "ads": [{"start_s": 1.0, "end_s": 12.0}]}
            first = self._write(root / "one", [failed])
            second = self._write(root / "two", [success])
            third = self._write(root / "three", [failed])
            target = root / "out" / "annotations.jsonl"
            _merge_jsonl([first, second, third], target)
            rows = [
                json.loads(line)
                for line in target.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 1)
            self.assertNotIn("llm_error", rows[0])
            self.assertEqual(len(rows[0]["ads"]), 1)

    def test_newer_timestamp_wins_between_successes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            older = {
                "feed": "A",
                "episode": "1",
                "ads": [{"start_s": 1.0, "end_s": 12.0}],
                "generated_at": "2026-01-01T00:00:00",
            }
            newer = {
                "feed": "A",
                "episode": "1",
                "ads": [{"start_s": 2.0, "end_s": 14.0}],
                "generated_at": "2026-02-01T00:00:00",
            }
            first = self._write(root / "one", [older])
            second = self._write(root / "two", [newer])
            target = root / "out" / "annotations.jsonl"
            _merge_jsonl([second, first], target)
            row = json.loads(target.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["generated_at"], "2026-02-01T00:00:00")


class ClusterBootstrapTest(unittest.TestCase):
    def test_bootstrap_returns_clustered_intervals(self) -> None:
        reports = [
            {
                "feed": "A",
                "duration_s": 3600.0,
                "metrics": {"matched": 1, "false_positives": 20, "false_negatives": 3},
                "matches": [{"start_error": 1.0, "end_error": 2.0}],
            },
            {
                "feed": "A",
                "duration_s": 3600.0,
                "metrics": {"matched": 1, "false_positives": 25, "false_negatives": 4},
                "matches": [{"start_error": 3.0, "end_error": 4.0}],
            },
            {
                "feed": "B",
                "duration_s": 3600.0,
                "metrics": {"matched": 4, "false_positives": 3, "false_negatives": 0},
                "matches": [{"start_error": 0.5, "end_error": 0.6}],
            },
        ]
        interval = blind_test_batch._cluster_bootstrap(reports, iterations=200, seed=1)
        for key in ("event_precision", "event_recall", "boundary_p95_s"):
            self.assertIn(key, interval)
            self.assertIsNotNone(interval[key]["lower"])
            self.assertIsNotNone(interval[key]["upper"])
            self.assertLessEqual(
                interval[key]["lower"], interval[key]["upper"], key
            )


class CoverageGateTest(unittest.TestCase):
    def test_missing_manifest_row_blocks_release(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            train.write_text(
                json.dumps({"feed": "A", "episode": "1"})
                + "\n"
                + json.dumps({"feed": "A", "episode": "2"})
                + "\n",
                encoding="utf-8",
            )
            blind = root / "blind.jsonl"
            blind.write_text(json.dumps({"feed": "B", "episode": "9"}) + "\n", encoding="utf-8")
            data = root / "data"
            data.mkdir()
            (data / "annotations.jsonl").write_text(
                json.dumps({"feed": "A", "episode": "1", "ads": []}) + "\n",
                encoding="utf-8",
            )
            (data / "blind_annotations.jsonl").write_text("", encoding="utf-8")
            (data / "blind_generated.jsonl").write_text("", encoding="utf-8")
            report = verify(train, blind, data, [], allow_unavailable=False)
            self.assertFalse(report["complete"])
            self.assertIn(
                {"feed": "A", "episode": "2", "source_sha256": ""},
                report["train_missing"],
            )
            self.assertIn(
                {"feed": "B", "episode": "9", "source_sha256": ""},
                report["blind_missing"],
            )
            self.assertIn(
                {"feed": "B", "episode": "9", "source_sha256": ""},
                report["blind_generated_missing"],
            )

    def test_blind_generated_must_cover_the_blind_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            train.write_text("", encoding="utf-8")
            blind = root / "blind.jsonl"
            blind.write_text(
                json.dumps({"feed": "B", "episode": "9", "source_sha256": "s" * 64})
                + "\n",
                encoding="utf-8",
            )
            data = root / "data"
            data.mkdir()
            (data / "annotations.jsonl").write_text("", encoding="utf-8")
            (data / "blind_annotations.jsonl").write_text(
                json.dumps({"feed": "B", "episode": "9", "source_sha256": "s" * 64})
                + "\n",
                encoding="utf-8",
            )
            (data / "blind_generated.jsonl").write_text(
                json.dumps(
                    {
                        "feed": "B",
                        "episode": "9",
                        "source_sha256": "x" * 64,
                        "ground_truth": "b.json",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (data / "blind_gt").mkdir()
            (data / "blind_gt" / "b.json").write_text(
                json.dumps({"source_sha256": "x" * 64, "ads": []}), encoding="utf-8"
            )
            report = verify(train, blind, data, [], allow_unavailable=False)
            self.assertFalse(report["complete"])
            self.assertTrue(report["blind_generated_missing"])

    def test_non_index_row_without_ground_truth_is_reported_not_crashed(self) -> None:
        """A transcript row leaking into blind_generated must fail the gate."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            train.write_text("", encoding="utf-8")
            blind = root / "blind.jsonl"
            blind.write_text(
                json.dumps({"feed": "B", "episode": "9", "source_sha256": "s" * 64})
                + "\n",
                encoding="utf-8",
            )
            data = root / "data"
            data.mkdir()
            (data / "annotations.jsonl").write_text("", encoding="utf-8")
            (data / "blind_annotations.jsonl").write_text(
                json.dumps({"feed": "B", "episode": "9", "source_sha256": "s" * 64})
                + "\n",
                encoding="utf-8",
            )
            (data / "blind_generated.jsonl").write_text(
                json.dumps(
                    {
                        "feed": "B",
                        "episode": "9",
                        "source_sha256": "s" * 64,
                        "segments": [{"start_s": 0.0, "end_s": 2.0, "text": "hi"}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (data / "blind_gt").mkdir()
            report = verify(train, blind, data, [], allow_unavailable=False)
            self.assertFalse(report["complete"])
            self.assertEqual(
                report["blind_ground_truth_missing"],
                [{"feed": "B", "episode": "9", "source_sha256": "s" * 64}],
            )

    def test_empty_transcript_blocks_release(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            train.write_text(
                json.dumps({"feed": "A", "episode": "1", "source_sha256": "s" * 64})
                + "\n",
                encoding="utf-8",
            )
            blind = root / "blind.jsonl"
            blind.write_text("", encoding="utf-8")
            data = root / "data"
            data.mkdir()
            (data / "annotations.jsonl").write_text(
                json.dumps({"feed": "A", "episode": "1", "source_sha256": "s" * 64, "ads": []})
                + "\n",
                encoding="utf-8",
            )
            (data / "transcripts.jsonl").write_text(
                json.dumps({"feed": "A", "episode": "1", "source_sha256": "s" * 64, "segments": []})
                + "\n",
                encoding="utf-8",
            )
            (data / "blind_annotations.jsonl").write_text("", encoding="utf-8")
            (data / "blind_generated.jsonl").write_text("", encoding="utf-8")
            report = verify(train, blind, data, [], allow_unavailable=False)
            self.assertFalse(report["complete"])
            self.assertEqual(len(report["transcripts_without_segments"]), 1)

    def test_explicit_unavailable_rows_are_accounted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            train.write_text(
                "\n".join(
                    json.dumps({"feed": "A", "episode": episode}) for episode in ("1", "2")
                )
                + "\n",
                encoding="utf-8",
            )
            blind = root / "blind.jsonl"
            blind.write_text("", encoding="utf-8")
            data = root / "data"
            data.mkdir()
            (data / "annotations.jsonl").write_text(
                json.dumps({"feed": "A", "episode": "1", "ads": []}) + "\n",
                encoding="utf-8",
            )
            (data / "blind_annotations.jsonl").write_text("", encoding="utf-8")
            (data / "blind_generated.jsonl").write_text("", encoding="utf-8")
            shard = root / "shard"
            shard.mkdir()
            (shard / "annotations.coverage.json").write_text(
                json.dumps(
                    {
                        "unavailable": [
                            {"feed": "A", "episode": "2", "reason": "HTTP 404"}
                        ],
                        "failed": [],
                    }
                ),
                encoding="utf-8",
            )
            report = verify(train, blind, data, [shard], allow_unavailable=True)
            self.assertTrue(report["complete"])
            self.assertEqual(
                report["unavailable_rows"],
                [{"feed": "A", "episode": "2", "source_sha256": ""}],
            )


class PublishHoldoutTest(unittest.TestCase):
    def test_blind_labels_are_not_published_and_old_copies_are_removed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            annotation = {
                "feed": "A",
                "episode": "1",
                "audio": "snapshots/a.mp3",
                "ads": [{"start_s": 10.0, "end_s": 25.0}],
                "labels_source": "ai_reviewed",
            }
            (source / "annotations.jsonl").write_text(
                json.dumps(annotation) + "\n", encoding="utf-8"
            )
            (source / "transcripts.jsonl").write_text("{}\n", encoding="utf-8")
            (source / "blind_annotations.jsonl").write_text("{}\n", encoding="utf-8")
            (source / "blind_generated.jsonl").write_text("{}\n", encoding="utf-8")
            (source / "blind_gt").mkdir()
            (source / "blind_gt" / "b.json").write_text("{}", encoding="utf-8")

            dest = root / "dest"
            dest.mkdir()
            (dest / "blind_annotations.jsonl").write_text("{}", encoding="utf-8")
            (dest / "blind_gt").mkdir()
            (dest / "blind_gt" / "old.json").write_text("{}", encoding="utf-8")

            with mock.patch.object(
                sys,
                "argv",
                [
                    "publish_annotation_data.py",
                    "--source",
                    str(source),
                    "--dest",
                    str(dest),
                    "--run-id",
                    "1",
                ],
            ):
                self.assertEqual(publish_main(), 0)

            self.assertTrue((dest / "annotations.jsonl").exists())
            self.assertFalse((dest / "blind_annotations.jsonl").exists())
            self.assertFalse((dest / "blind_generated.jsonl").exists())
            self.assertFalse((dest / "blind_gt").exists())
            index = json.loads((dest / "index.json").read_text(encoding="utf-8"))
            self.assertFalse(index["holdout"]["published"])

    def test_new_batch_keeps_episodes_already_in_the_repository(self) -> None:
        """一次只发布少量新集时，历史训练集（含人工标签）不能被整批覆盖。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "annotations.jsonl").write_text(
                json.dumps(
                    {
                        "feed": "B",
                        "episode": "2",
                        "source_sha256": "b" * 64,
                        "audio": "snapshots/b.mp3",
                        "ads": [{"start_s": 1.0, "end_s": 12.0}],
                        "labels_source": "ai_reviewed",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (source / "transcripts.jsonl").write_text(
                json.dumps({"feed": "B", "episode": "2", "source_sha256": "b" * 64}) + "\n",
                encoding="utf-8",
            )

            dest = root / "dest"
            dest.mkdir()
            (dest / "annotations.jsonl").write_text(
                json.dumps(
                    {
                        "feed": "A",
                        "episode": "1",
                        "source_sha256": "a" * 64,
                        "audio": "snapshots/a.mp3",
                        "ads": [{"start_s": 5.0, "end_s": 20.0}],
                        "labels_source": "human",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (dest / "transcripts.jsonl").write_text(
                json.dumps({"feed": "A", "episode": "1", "source_sha256": "a" * 64}) + "\n",
                encoding="utf-8",
            )

            with mock.patch.object(
                sys,
                "argv",
                [
                    "publish_annotation_data.py",
                    "--source",
                    str(source),
                    "--dest",
                    str(dest),
                    "--run-id",
                    "1",
                ],
            ):
                self.assertEqual(publish_main(), 0)

            rows = [
                json.loads(line)
                for line in (dest / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 2)
            by_episode = {row["episode"]: row for row in rows}
            self.assertEqual(by_episode["1"]["labels_source"], "human")
            self.assertEqual(by_episode["2"]["labels_source"], "ai_reviewed")


class CacheIdentityTest(unittest.TestCase):
    def test_same_episode_with_new_audio_is_a_different_cache_entry(self) -> None:
        from scripts.annotate_release_episodes import _identity_key

        first = {"feed": "A", "episode": "1", "source_sha256": "a" * 64}
        second = {"feed": "A", "episode": "1", "source_sha256": "b" * 64}
        self.assertNotEqual(_identity_key(first), _identity_key(second))

    def test_merge_keeps_both_audio_variants(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "one" / "annotations.jsonl"
            first.parent.mkdir(parents=True)
            first.write_text(
                json.dumps(
                    {"feed": "A", "episode": "1", "source_sha256": "a" * 64, "ads": []}
                )
                + "\n",
                encoding="utf-8",
            )
            second = root / "two" / "annotations.jsonl"
            second.parent.mkdir(parents=True)
            second.write_text(
                json.dumps(
                    {"feed": "A", "episode": "1", "source_sha256": "b" * 64, "ads": []}
                )
                + "\n",
                encoding="utf-8",
            )
            target = root / "out" / "annotations.jsonl"
            _merge_jsonl([first, second], target)
            rows = target.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 2)


class SeedCacheTest(unittest.TestCase):
    def test_resume_cache_is_filtered_to_current_manifests(self) -> None:
        from scripts.seed_annotation_cache import seed

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            out = root / "out"
            base.mkdir()
            out.mkdir()
            train = root / "train.jsonl"
            train.write_text(
                json.dumps({"feed": "A", "episode": "1", "source_sha256": "s" * 64})
                + "\n",
                encoding="utf-8",
            )
            blind = root / "blind.jsonl"
            blind.write_text("", encoding="utf-8")
            rows = [
                {"feed": "A", "episode": "1", "source_sha256": "s" * 64, "ads": []},
                {"feed": "B", "episode": "1", "source_sha256": "t" * 64, "ads": []},
            ]
            (base / "annotations.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
            (base / "blind_generated.jsonl").write_text(
                json.dumps({"feed": "B", "episode": "1", "source_sha256": "t" * 64})
                + "\n",
                encoding="utf-8",
            )
            report = seed(base, out, train, blind)
            kept = [
                json.loads(line)
                for line in (out / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["feed"], "A")
            self.assertEqual(report["annotations.jsonl"]["dropped"], 1)
            self.assertEqual(
                (out / "blind_generated.jsonl").read_text(encoding="utf-8"), ""
            )

    def test_demoted_blind_episode_reuses_its_transcript_for_training(self) -> None:
        from scripts.seed_annotation_cache import seed

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            out = root / "out"
            base.mkdir()
            out.mkdir()
            # 旧盲测集里的一集，现在被降级进训练清单。
            demoted = {"feed": "A", "episode": "1", "source_sha256": "s" * 64}
            train = root / "train.jsonl"
            train.write_text(json.dumps(demoted) + "\n", encoding="utf-8")
            blind = root / "blind.jsonl"
            blind.write_text("", encoding="utf-8")
            (base / "blind_transcripts.jsonl").write_text(
                json.dumps(
                    {
                        **demoted,
                        "segments": [{"start_s": 0.0, "end_s": 2.0, "text": "hi"}],
                        "results": {},
                        "ads": [],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            report = seed(base, out, train, blind)
            kept = [
                json.loads(line)
                for line in (out / "transcripts.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["source_sha256"], "s" * 64)
            self.assertEqual(report["transcripts.jsonl"]["from_other_set"], 1)

    def test_malformed_blind_index_row_is_dropped_so_it_can_be_rewritten(self) -> None:
        from scripts.seed_annotation_cache import seed

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            out = root / "out"
            base.mkdir()
            out.mkdir()
            identity = {"feed": "B", "episode": "1", "source_sha256": "s" * 64}
            train = root / "train.jsonl"
            train.write_text("", encoding="utf-8")
            blind = root / "blind.jsonl"
            blind.write_text(json.dumps(identity) + "\n", encoding="utf-8")
            (base / "blind_generated.jsonl").write_text(
                json.dumps({**identity, "segments": [{"start_s": 0.0, "end_s": 1.0}]})
                + "\n",
                encoding="utf-8",
            )
            report = seed(base, out, train, blind)
            self.assertEqual(
                (out / "blind_generated.jsonl").read_text(encoding="utf-8"), ""
            )
            self.assertEqual(report["blind_generated.jsonl"]["kept"], 0)

    def test_transcript_rows_never_leak_into_blind_generated(self) -> None:
        from scripts.seed_annotation_cache import seed

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            out = root / "out"
            base.mkdir()
            out.mkdir()
            identity = {"feed": "B", "episode": "1", "source_sha256": "s" * 64}
            train = root / "train.jsonl"
            train.write_text("", encoding="utf-8")
            blind = root / "blind.jsonl"
            blind.write_text(json.dumps(identity) + "\n", encoding="utf-8")
            (base / "blind_transcripts.jsonl").write_text(
                json.dumps({**identity, "segments": [{"start_s": 0.0, "end_s": 1.0, "text": "hi"}]})
                + "\n",
                encoding="utf-8",
            )
            (base / "blind_generated.jsonl").write_text(
                json.dumps({**identity, "ground_truth": "b.json"}) + "\n",
                encoding="utf-8",
            )
            seed(base, out, train, blind)
            generated = [
                json.loads(line)
                for line in (out / "blind_generated.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(generated), 1)
            self.assertEqual(generated[0]["ground_truth"], "b.json")
            self.assertNotIn("segments", generated[0])


class ResumeCompactionTest(unittest.TestCase):
    def test_empty_transcripts_are_dropped_so_the_episode_runs_again(self) -> None:
        from scripts.annotate_release_episodes import _compact_resume_files

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations = root / "annotations.jsonl"
            transcripts = root / "transcripts.jsonl"
            stale = {"feed": "A", "episode": "1", "source_sha256": "s" * 64}
            good = {"feed": "B", "episode": "2", "source_sha256": "t" * 64}
            transcripts.write_text(
                json.dumps({**stale, "segments": []})
                + "\n"
                + json.dumps({**good, "segments": [{"start_s": 0.0, "end_s": 1.0, "text": "hi"}]})
                + "\n"
                + json.dumps({**good, "segments": [{"start_s": 0.0, "end_s": 2.0, "text": "hi"}]})
                + "\n",
                encoding="utf-8",
            )
            annotations.write_text(
                json.dumps({**stale, "ads": []})
                + "\n"
                + json.dumps({**good, "ads": []})
                + "\n",
                encoding="utf-8",
            )
            _compact_resume_files(annotations, transcripts)
            kept_transcripts = [
                json.loads(line)
                for line in transcripts.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            kept_annotations = [
                json.loads(line)
                for line in annotations.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([row["feed"] for row in kept_transcripts], ["B"])
            self.assertEqual(len(kept_transcripts[0]["segments"]), 1)
            self.assertEqual([row["feed"] for row in kept_annotations], ["B"])

    def test_reviewed_repo_row_beats_stale_artifact_row(self) -> None:
        from scripts.seed_annotation_cache import seed

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            out = root / "out"
            base.mkdir()
            out.mkdir()
            identity = {"feed": "A", "episode": "1", "source_sha256": "s" * 64}
            train = root / "train.jsonl"
            train.write_text(json.dumps(identity) + "\n", encoding="utf-8")
            blind = root / "blind.jsonl"
            blind.write_text("", encoding="utf-8")
            # 仓库里已经复核过的行
            (out / "annotations.jsonl").write_text(
                json.dumps({**identity, "ads": [{"start_s": 10.0, "end_s": 20.0}], "labels_source": "human"})
                + "\n",
                encoding="utf-8",
            )
            # artifact 里的旧机器标注
            (base / "annotations.jsonl").write_text(
                json.dumps({**identity, "ads": [], "labels_source": "ai_reviewed"})
                + "\n",
                encoding="utf-8",
            )
            seed(base, out, train, blind)
            kept = [
                json.loads(line)
                for line in (out / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["labels_source"], "human")
            self.assertEqual(len(kept[0]["ads"]), 1)


class QuotaFailureTest(unittest.TestCase):
    def test_daily_quota_is_not_retried(self) -> None:
        from dai_detect.llm import _daily_quota_exhausted

        class QuotaError(Exception):
            status_code = 429

        self.assertTrue(
            _daily_quota_exhausted(
                QuotaError("429 quota exceeded: generate_content_per_day")
            )
        )

    def test_per_minute_rate_limit_is_retried(self) -> None:
        from dai_detect.llm import _daily_quota_exhausted

        class RateError(Exception):
            status_code = 429

        self.assertFalse(_daily_quota_exhausted(RateError("429 too many requests per minute")))


class FeedIdentityTest(unittest.TestCase):
    def test_same_url_different_names_share_a_key(self) -> None:
        url = "https://feeds.megaphone.fm/GLT4787413333/"
        self.assertEqual(
            canonical_feed_key("The Rest Is History", url),
            canonical_feed_key("Rest Is History", url),
        )

    def test_feed_key_blocks_renamed_training_feed(self) -> None:
        url = "https://feeds.twit.tv/twit.xml"
        key = canonical_feed_key("This Week in Tech", url)
        model = {
            "training_identity": {
                "audio_ids": [],
                "source_sha256": [],
                "feeds": ["This Week in Tech"],
                "feed_keys": [key],
            }
        }
        independence, problems = _independence_check(
            {"id": "x", "source_sha256": "y"}, model, "TWiT", feed_url=url
        )
        self.assertTrue(independence["feed_seen_in_training"])
        self.assertFalse(independence["independent"])
        self.assertTrue(problems)


class EmptyGroundTruthIdentityTest(unittest.TestCase):
    def test_audio_identity_still_applies_to_no_ad_sets(self) -> None:
        timeline_audio = {"id": "a" * 64, "source_sha256": "s" * 64}
        missing, mismatches, warnings = _identity_checks(
            timeline_audio,
            {"source_sha256": "s" * 64, "audio_id": "b" * 64, "audio_id_kind": "x"},
            True,
        )
        # source 相同，仅 PCM 指纹漂移时只告警。
        self.assertEqual(mismatches, [])
        self.assertTrue(warnings)


class ManualReviewTest(unittest.TestCase):
    def test_worklist_keeps_candidate_boundaries(self) -> None:
        rows = [
            {
                "feed": "A",
                "episode": "1",
                "audio": "snapshots/a.mp3",
                "ads": [{"start_s": 10.0, "end_s": 25.0, "type": "third_party_inserted"}],
                "labels_source": "ai_reviewed",
            }
        ]
        worklist = build_worklist(rows, "ai_reviewed")
        self.assertEqual(len(worklist), 1)
        ad = worklist[0]["ads"][0]
        self.assertEqual(ad["candidate_start_s"], 10.0)
        self.assertIsNone(ad["start_s"])

    def test_apply_requires_listening_and_edge_verification(self) -> None:
        rows = [
            {
                "feed": "A",
                "episode": "1",
                "source_sha256": "s" * 64,
                "duration_s": 200.0,
                "ads": [],
                "labels_source": "ai_reviewed",
            }
        ]
        review = {
            "feed": "A",
            "episode": "1",
            "source_sha256": "s" * 64,
            "reviewer": "human",
            "reviewed_at": "2026-11-09T00:00:00",
            "listened": True,
            "ads": [
                {
                    "start_s": 120.0,
                    "end_s": 151.42,
                    "start_verified": True,
                    "end_verified": False,
                }
            ],
        }
        updated, rejected = apply_review(rows, [review])
        self.assertEqual(updated[0]["labels_source"], "ai_reviewed")
        self.assertEqual(len(rejected), 1)

    def test_review_for_another_audio_variant_is_rejected(self) -> None:
        rows = [
            {
                "feed": "A",
                "episode": "1",
                "source_sha256": "a" * 64,
                "duration_s": 200.0,
                "ads": [],
                "labels_source": "ai_reviewed",
            }
        ]
        review = {
            "feed": "A",
            "episode": "1",
            "source_sha256": "b" * 64,
            "reviewer": "human",
            "reviewed_at": "2026-11-09T00:00:00",
            "listened": True,
            "ads": [
                {
                    "start_s": 120.0,
                    "end_s": 151.42,
                    "start_verified": True,
                    "end_verified": True,
                }
            ],
        }
        updated, rejected = apply_review(rows, [review])
        self.assertEqual(updated[0]["labels_source"], "ai_reviewed")
        self.assertEqual(len(rejected), 1)

    def test_agent_transcript_review_must_not_claim_audio_listening(self) -> None:
        rows = [
            {
                "feed": "A",
                "episode": "1",
                "source_sha256": "s" * 64,
                "duration_s": 200.0,
                "ads": [],
                "labels_source": "ai_reviewed",
            }
        ]
        ad = {
            "start_s": 120.0,
            "end_s": 151.42,
            "start_verified": True,
            "end_verified": True,
        }
        base = {
            "feed": "A",
            "episode": "1",
            "source_sha256": "s" * 64,
            "reviewer": "agent",
            "reviewed_at": "2026-11-09T00:00:00",
            "label_method": "agent_transcript_review",
            "ads": [ad],
        }
        _, rejected = apply_review(rows, [{**base, "listened": True, "review_basis": "transcript"}])
        self.assertTrue(rejected)

        _, rejected = apply_review(rows, [{**base, "listened": False, "review_basis": "audio"}])
        self.assertTrue(rejected)

        updated, rejected = apply_review(
            rows, [{**base, "listened": False, "review_basis": "transcript"}]
        )
        self.assertEqual(rejected, [])
        self.assertEqual(updated[0]["labels_source"], "human")
        self.assertEqual(updated[0]["ads"][0]["label_method"], "agent_transcript_review")
        self.assertFalse(updated[0]["boundary_review"]["listened"])

    def test_verified_review_marks_episode_human(self) -> None:
        rows = [
            {
                "feed": "A",
                "episode": "1",
                "source_sha256": "s" * 64,
                "duration_s": 200.0,
                "ads": [],
                "labels_source": "ai_reviewed",
            }
        ]
        review = {
            "feed": "A",
            "episode": "1",
            "source_sha256": "s" * 64,
            "reviewer": "human",
            "reviewed_at": "2026-11-09T00:00:00",
            "listened": True,
            "ads": [
                {
                    "start_s": 120.0,
                    "end_s": 151.42,
                    "start_verified": True,
                    "end_verified": True,
                    "candidate_start_s": 121.15,
                    "candidate_end_s": 150.9,
                }
            ],
        }
        updated, rejected = apply_review(rows, [review])
        self.assertEqual(rejected, [])
        self.assertEqual(updated[0]["labels_source"], "human")
        self.assertEqual(updated[0]["ads"][0]["label_method"], "human_audio_review")
        self.assertEqual(updated[0]["ads"][0]["candidate_start_s"], 121.15)


if __name__ == "__main__":
    unittest.main()
