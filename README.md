# MuSiQue 3-Hop Retrieval Assignment

Implement a **pure-Python** multi-hop retrieval algorithm in [`retrieve.py`](retrieve.py) to find the **3 supporting paragraphs** (out of 6,869 passages in `data/passages.json`) for 50 3-hop MuSiQue questions.

## What You Need to Do
1. Fork this repo and edit **only `retrieve.py`**.
2. Implement:
   - `retrieve(query: str, paragraphs: list[dict], k: int = 10) -> list[int]`
   - Optionally customize `setup(paragraphs: list[dict]) -> None` (called once before queries).
3. Open a Pull Request against `main`.
4. GitHub Actions will run your `retrieve.py` on the 50 questions and post your scores (`All-Hop Recall@5`, `Recall@k`, `Precision@k`, `nDCG@k`, and latency) right on the PR page.

### Rules
- Pure Python standard library only (no LLM APIs, no external API calls).
- Ground-truth supporting paragraph IDs and answers are **not** in this repository.
- Run locally (sanity check, no answers) before opening a PR:
  ```bash
  python3 run_eval.py --k 10
  ```

### Ideas to Beat the BM25 Baseline
- Iterative / multi-hop query expansion (extract entities, capitalized phrases, or high-IDF terms from top-1/top-2 paragraphs and retrieve again)
- Paragraph-to-paragraph similarity / entity-overlap graph + Personalized PageRank (PPR)
- Pseudo-relevance feedback (RM3)
- Reciprocal Rank Fusion (RRF) across hops & lexical features (BM25 + title boost + bigram match)

---

## One-Time Repo Setup (Maintainer)
1. Push this repo as a **public** GitHub repository (`.local_secrets/` is gitignored — never commit it!).
2. Go to **Settings → Secrets and variables → Actions → New repository secret**:
   - Name: `GROUND_TRUTH_JSON`
   - Value: paste the contents of `.local_secrets/ground_truth_secret.json`
3. That's it! When a first-time contributor opens a PR from a fork, click **Approve and run** if GitHub asks.
