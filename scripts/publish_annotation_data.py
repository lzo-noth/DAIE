#!/usr/bin/env python3
"""Copy non-audio *training* annotation data from a pipeline output into the repo.

Blind-holdout labels are deliberately not published. Committing the blind
ground truth turns the final holdout into a de-facto training signal: anyone
editing features or thresholds can inspect the exact start/end times they are
being scored against. Feed-disjoint splits alone do not prevent that.

What is published:
  - ``annotations.jsonl`` / ``transcripts.jsonl`` for training episodes
  - ``index.json`` with counts and dataset identity

What stays private (Actions artifact / separate evaluation repo):
  - ``blind_annotations.jsonl`` / ``blind_transcripts.jsonl``
  - ``blind_generated.jsonl`` and ``blind_gt/*.json``

Audio snapshots stay in the Actions artifact because training needs the exact
bytes; local snapshot paths inside the JSONL rows are rewritten to
``snapshots/<file>`` so the files stay relocatable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

PUBLISHED_JSONL = (
    "annotations.jsonl",
    "transcripts.jsonl",
)
HOLDOUT_JSONL = (
    "blind_annotations.jsonl",
    "blind_transcripts.jsonl",
    "blind_generated.jsonl",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relocate(row: dict, snapshot_dir: str = "snapshots") -> dict:
    audio = row.get("audio")
    if isinstance(audio, str) and audio:
        row["audio"] = f"{snapshot_dir}/{Path(audio).name}"
    ground_truth = row.get("ground_truth")
    if isinstance(ground_truth, str) and ground_truth:
        row["ground_truth"] = f"blind_gt/{Path(ground_truth).name}"
    return row


def _identity(row: dict) -> tuple[str, str, str]:
    return (
        str(row.get("feed") or "unknown"),
        str(row.get("episode") or ""),
        str(row.get("source_sha256") or ""),
    )


# 人工复核过的标签不能被流水线的机器标签覆盖回去。
_LABEL_PRIORITY = {"human": 3, "ai_reviewed": 2, "llm_weak": 1}


def _rank(row: dict) -> int:
    return _LABEL_PRIORITY.get(str(row.get("labels_source") or ""), 0)


def _publish_jsonl(source: Path, target: Path, snapshot_dir: str = "snapshots") -> dict:
    """Merge the pipeline output into the published file instead of replacing it.

    一次只标注一小批新集时，``out/release/annotations.jsonl`` 只包含这批集；
    直接覆盖会把仓库里历史训练集（人工标注）整批删掉。
    """
    merged: dict[tuple[str, str, str], dict] = {}
    if target.exists():
        for line in target.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            merged[_identity(row)] = row
    added = 0
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = _relocate(json.loads(line), snapshot_dir)
        key = _identity(row)
        previous = merged.get(key)
        if previous is not None and _rank(previous) >= _rank(row):
            continue
        merged[key] = row
        added += 1
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in merged.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(merged), "sha256": _sha256(target), "added": added}


def _validate_published(dest: Path, index: dict) -> None:
    """Fail if the index describes files that are not on disk as described.

    The index and the data files are generated in the same step, but a partial
    publish or a later manual edit can leave metadata pointing at another
    batch. Publishing must fail loudly instead of shipping inconsistent counts,
    hashes or a stale ``published_at``.
    """
    for name, meta in (index.get("files") or {}).items():
        path = dest / name
        if not path.exists():
            raise SystemExit(f"index 引用了不存在的文件: {path}")
        rows = sum(
            1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
        if int(meta.get("rows") or 0) != rows:
            raise SystemExit(
                f"{name} 行数不一致: index={meta.get('rows')} 实际={rows}"
            )
        if str(meta.get("sha256") or "") != _sha256(path):
            raise SystemExit(f"{name} 的 sha256 与 index 不一致")
    expected_episodes = int(index.get("episodes") or 0)
    actual = index["files"].get("annotations.jsonl", {}).get("rows", 0)
    if expected_episodes != actual:
        raise SystemExit(
            f"index episodes={expected_episodes} 与 annotations 行数={actual} 不一致"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="pipeline 输出目录（含 out/release）")
    parser.add_argument("--dest", type=Path, required=True, help="仓库内数据集目录")
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""))
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", ""))
    args = parser.parse_args()

    published: dict[str, dict] = {}
    for name in PUBLISHED_JSONL:
        source = args.source / name
        if not source.exists():
            continue
        # 合并后的 artifact 把所有音频都放在 snapshots/。
        published[name] = _publish_jsonl(source, args.dest / name, "snapshots")

    # 撤回历史版本里已经公开的盲测真值，避免旧提交继续泄露 holdout。
    removed = []
    for name in HOLDOUT_JSONL:
        target = args.dest / name
        if target.exists():
            target.unlink()
            removed.append(str(target))
    blind_gt = args.dest / "blind_gt"
    if blind_gt.is_dir():
        shutil.rmtree(blind_gt)
        removed.append(str(blind_gt))

    holdout_rows = 0
    blind_generated = args.source / "blind_generated.jsonl"
    if blind_generated.exists():
        holdout_rows = sum(
            1 for line in blind_generated.read_text(encoding="utf-8").splitlines() if line.strip()
        )

    if not published:
        print(f"{args.source} 没有可发布的数据", flush=True)
        return 1

    labels_sources: set[str] = set()
    feeds: list[str] = []
    ads = 0
    annotations = args.source / "annotations.jsonl"
    if annotations.exists():
        for line in annotations.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("labels_source"):
                labels_sources.add(str(row["labels_source"]))
            if row.get("feed"):
                feeds.append(str(row["feed"]))
            ads += len(row.get("ads") or [])

    index = {
        "published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": args.run_id,
        "llm_model": args.model,
        "labels_sources": sorted(labels_sources),
        "files": published,
        "episodes": published.get("annotations.jsonl", {}).get("rows", 0),
        "feeds": len(set(feeds)),
        "ads": ads,
        "holdout": {
            "published": False,
            "episodes": holdout_rows,
            "location": "actions_artifact",
            "note": "盲测标签不进入公开仓库，避免评测集被逐步适配",
        },
        "removed_holdout_files": removed,
    }
    args.dest.mkdir(parents=True, exist_ok=True)
    (args.dest / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _validate_published(args.dest, index)
    print(json.dumps(index, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
