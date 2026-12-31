"""
Scores predictions.json against ground truth (pure Python stdlib only).

Reads ground truth either from:
  - --ground-truth path/to/gt.json, OR
  - GROUND_TRUTH_JSON environment variable (used in GitHub Actions).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


def _dcg_at_k(ranked_ids: list[int], gold_set: set[int], k: int) -> float:
    score = 0.0
    for idx, pid in enumerate(ranked_ids[:k]):
        if pid in gold_set:
            score += 1.0 / math.log2(idx + 2)
    return score


def _ndcg_at_k(ranked_ids: list[int], gold_set: set[int], k: int) -> float:
    ideal_hits = min(len(gold_set), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return _dcg_at_k(ranked_ids, gold_set, k) / idcg


def evaluate(payload: dict, ground_truth: dict[str, list[int]]) -> dict:
    preds: dict[str, list[int]] = payload.get("predictions", {})
    n = len(ground_truth)
    if n == 0:
        raise ValueError("Ground truth is empty.")

    ks = (3, 5, 10)
    totals = {
        f"recall@{k}": 0.0 for k in ks
    } | {
        f"precision@{k}": 0.0 for k in ks
    } | {
        f"all_hop@{k}": 0.0 for k in ks
    } | {
        f"ndcg@{k}": 0.0 for k in ks
    }

    for qid, gids_raw in ground_truth.items():
        gold = {int(x) for x in gids_raw}
        ranked = [int(x) for x in preds.get(qid, [])]
        for k in ks:
            topk = ranked[:k]
            hits = sum(1 for pid in topk if pid in gold)
            totals[f"recall@{k}"] += hits / len(gold)
            totals[f"precision@{k}"] += hits / k
            totals[f"all_hop@{k}"] += 1.0 if hits == len(gold) else 0.0
            totals[f"ndcg@{k}"] += _ndcg_at_k(ranked, gold, k)

    metrics = {name: val / n for name, val in totals.items()}
    metrics["num_questions"] = n
    metrics["setup_seconds"] = payload.get("setup_seconds", 0.0)
    metrics["avg_query_seconds"] = payload.get("avg_query_seconds", 0.0)
    return metrics


def format_markdown(m: dict) -> str:
    n = m["num_questions"]
    lines = [
        f"### Retrieval Eval Results ({n} × 3-hop MuSiQue)",
        "",
        "| Metric | Score | Notes |",
        "| :--- | :---: | :--- |",
        f"| **All-Hop Recall@5** | **{m['all_hop@5']:.4f}** | All 3 gold paragraphs in top-5 |",
        f"| All-Hop Recall@10 | {m['all_hop@10']:.4f} | All 3 gold paragraphs in top-10 |",
        f"| Recall@3 / Precision@3 | {m['recall@3']:.4f} | Identical for 3 gold paragraphs |",
        f"| Recall@5 | {m['recall@5']:.4f} | Fraction of 3 gold paras in top-5 |",
        f"| Precision@5 | {m['precision@5']:.4f} | Max possible = `0.6000` (3/5) |",
        f"| Recall@10 | {m['recall@10']:.4f} | Fraction of 3 gold paras in top-10 |",
        f"| Precision@10 | {m['precision@10']:.4f} | Max possible = `0.3000` (3/10) |",
        f"| nDCG@5 | {m['ndcg@5']:.4f} | Rank-weighted top-5 score |",
        f"| nDCG@10 | {m['ndcg@10']:.4f} | Rank-weighted top-10 score |",
        f"| Setup time | {m['setup_seconds']:.2f} s | One-time `setup()` |",
        f"| Avg latency | {m['avg_query_seconds']:.4f} s/q | Per-query `retrieve()` |",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="predictions.json")
    parser.add_argument("--ground-truth", default="")
    parser.add_argument("--out-md", default="")
    args = parser.parse_args()

    payload = json.loads(Path(args.predictions).read_text(encoding="utf-8"))

    if args.ground_truth:
        gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
    elif os.environ.get("GROUND_TRUTH_JSON"):
        gt = json.loads(os.environ["GROUND_TRUTH_JSON"])
    else:
        print("Error: pass --ground-truth or set GROUND_TRUTH_JSON", file=sys.stderr)
        sys.exit(1)

    metrics = evaluate(payload, gt)
    md = format_markdown(metrics)
    print(md)
    if args.out_md:
        Path(args.out_md).write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
