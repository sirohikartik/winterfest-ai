"""
Runs retrieve.py on the sanitized 50 3-hop MuSiQue questions and writes predictions.json.
Pure Python stdlib only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import retrieve as student


def _normalize_ids(raw: object, valid_ids: set[int], k: int) -> list[int]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[int] = []
    seen: set[int] = set()
    for item in raw:
        try:
            pid = int(item)
        except (TypeError, ValueError):
            continue
        if pid in valid_ids and pid not in seen:
            out.append(pid)
            seen.add(pid)
            if len(out) >= k:
                break
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--passages", default="data/passages.json")
    parser.add_argument("--questions", default="data/questions.json")
    parser.add_argument("--out", default="predictions.json")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    passages = json.loads(Path(args.passages).read_text(encoding="utf-8"))
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    valid_ids = {int(p["id"]) for p in passages}

    t_setup_start = time.perf_counter()
    if hasattr(student, "setup") and callable(student.setup):
        student.setup(passages)
    setup_seconds = time.perf_counter() - t_setup_start

    preds: dict[str, list[int]] = {}
    t_query_start = time.perf_counter()
    for q in questions:
        raw = student.retrieve(q["question"], passages, k=args.k)
        preds[q["id"]] = _normalize_ids(raw, valid_ids, args.k)
    total_query_seconds = time.perf_counter() - t_query_start

    payload = {
        "k": args.k,
        "num_questions": len(questions),
        "setup_seconds": round(setup_seconds, 4),
        "total_query_seconds": round(total_query_seconds, 4),
        "avg_query_seconds": round(total_query_seconds / max(len(questions), 1), 4),
        "predictions": preds,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Ran {len(questions)} queries (top-{args.k}) | "
        f"setup={setup_seconds:.2f}s | queries={total_query_seconds:.2f}s | "
        f"avg={payload['avg_query_seconds']:.4f}s/q"
    )


if __name__ == "__main__":
    main()
