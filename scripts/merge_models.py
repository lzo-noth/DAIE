#!/usr/bin/env python3
"""Merge independently trained window classifiers into one ensemble file.

Training is reproducible run-to-run, but not across small feature shifts: a
2e-6 perturbation of the feature means sends the MLP to a different minimum and
moves blind event F1 by ~0.07. Averaging several members replaces that single
draw with the ensemble mean, so the deployed model no longer depends on which
chaotic minimum training happened to land in.

Only classifiers with the same feature contract can be merged. The boundary
model is not merged here: each run keeps its own onset/offset heads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dai_detect.single_features import WINDOW_FEATURE_SCHEMA  # noqa: E402


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"{path} 不是模型 JSON")
    return payload


def _contract(payload: dict) -> tuple:
    return (
        tuple(payload.get("features") or []),
        payload.get("feature_schema"),
        payload.get("input_schema"),
        tuple(payload.get("context_spans") or []),
        bool(payload.get("speech_cues")),
    )


def _union_identity(payloads: list[dict]) -> dict:
    """Blind acceptance needs the union of the members' training identity."""
    merged: dict[str, list[str]] = {}
    for payload in payloads:
        identity = payload.get("training_identity") or {}
        for key, values in identity.items():
            if not isinstance(values, list):
                continue
            bucket = merged.setdefault(key, [])
            for value in values:
                text = str(value)
                if text and text not in bucket:
                    bucket.append(text)
    return {key: sorted(values) for key, values in merged.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        nargs="+",
        action="extend",
        required=True,
        help="成员模型 JSON；可写成 --model a.json b.json，也可重复 --model",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    payloads = [_load(path) for path in args.model]
    for path, payload in zip(args.model, payloads):
        if payload.get("kind") == "ensemble":
            raise SystemExit(f"{path} 已经是集成模型，不能再次合并")
        if payload.get("feature_schema") != WINDOW_FEATURE_SCHEMA:
            raise SystemExit(f"{path} 的特征 schema 不是当前版本")
    contracts = {_contract(payload) for payload in payloads}
    if len(contracts) > 1:
        raise SystemExit("成员的特征口径不一致（特征名/schema/上下文/内容线索）")
    data_versions = {str(payload.get("data_version", "")) for payload in payloads}
    if len(data_versions) > 1:
        raise SystemExit(f"成员的 data_version 不一致：{sorted(data_versions)}")

    first = payloads[0]
    merged = {
        "version": 1,
        "kind": "ensemble",
        "feature_schema": first.get("feature_schema"),
        "input_schema": first.get("input_schema"),
        "context_spans": list(first.get("context_spans") or []),
        "speech_cues": bool(first.get("speech_cues")),
        "cue_schema": first.get("cue_schema"),
        "features": list(first.get("features") or []),
        "threshold": sum(float(p.get("threshold", 0.5)) for p in payloads) / len(payloads),
        "model_version": "ensemble("
        + "+".join(str(p.get("model_version", "")) for p in payloads)
        + ")",
        "data_version": first.get("data_version", ""),
        "git_commit": first.get("git_commit", ""),
        "trained_at": first.get("trained_at", ""),
        "target_scope": first.get("target_scope") or {},
        "training_identity": _union_identity(payloads),
        "metrics": {
            "members": [
                {
                    "model_version": p.get("model_version", ""),
                    "threshold": p.get("threshold"),
                    "event": (p.get("metrics") or {}).get("event"),
                    "window": (p.get("metrics") or {}).get("window"),
                }
                for p in payloads
            ]
        },
        "members": payloads,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged), encoding="utf-8")
    print(
        f"[merge] {len(payloads)} 个成员 -> {args.out} "
        f"threshold={merged['threshold']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
