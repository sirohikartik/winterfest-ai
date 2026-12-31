# Winterfest AI — MuSiQue 3-Hop Retrieval Assignment

Implement a **pure-Python** multi-hop retrieval algorithm in [`retrieve.py`](retrieve.py) to find the **3 supporting paragraphs** (out of 6,869 passages in `data/passages.json`) for 50 3-hop MuSiQue questions.

> **Demo PR:** See [PR #1](https://github.com/sirohikartik/winterfest-ai/pull/1) for an example submission and the automated evaluation comment posted by GitHub Actions.

---

## Baseline to Beat (Starter BM25 in `retrieve.py`)

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **All-Hop Recall@5** | **0.0400** | All 3 gold paragraphs in top-5 |
| All-Hop Recall@10 | 0.0800 | All 3 gold paragraphs in top-10 |
| Recall@3 / Precision@3 | 0.3333 | Identical for 3 gold paragraphs |
| Recall@5 | 0.3667 | Fraction of 3 gold paras in top-5 |
| Precision@5 | 0.2200 | Max possible = `0.6000` (3/5) |
| Recall@10 | 0.4467 | Fraction of 3 gold paras in top-10 |
| Precision@10 | 0.1340 | Max possible = `0.3000` (3/10) |
| nDCG@5 | 0.4032 | Rank-weighted top-5 score |
| nDCG@10 | 0.4391 | Rank-weighted top-10 score |

---

## How to Submit the Assignment

1. **Fork this repository**
   Click **Fork** at the top right of `https://github.com/sirohikartik/winterfest-ai`.

2. **Clone your fork & create a branch**
   ```bash
   git clone https://github.com/<your-username>/winterfest-ai.git
   cd winterfest-ai
   git checkout -b submission/<your-name>
   ```

3. **Edit ONLY `retrieve.py`**
   The repo ships with a starter pure-Python BM25 baseline so you can see the exact API. Replace or improve:
   - `setup(paragraphs: list[dict]) -> None` *(optional, called once before the query loop to pre-index the 6,869 passages)*
   - `retrieve(query: str, paragraphs: list[dict], k: int = 10) -> list[int]` *(required, returns top-`k` paragraph IDs ranked most-to-least relevant)*

   Each paragraph dict has:
   ```python
   {"id": int, "title": str, "text": str}
   ```

4. **Test locally (sanity check — no answers are included)**
   ```bash
   python3 run_eval.py --k 10
   ```
   Confirm it runs cleanly, finishes quickly, and writes `predictions.json` (do **not** commit `predictions.json` — it is already gitignored).

5. **Commit & push your branch**
   ```bash
   git add retrieve.py
   git commit -m "Submission: <short description of your algorithm>"
   git push -u origin submission/<your-name>
   ```

6. **Open a Pull Request against `main`**
   - Go to `https://github.com/sirohikartik/winterfest-ai` and click **Compare & pull request**.
   - Title your PR clearly (e.g., `Submission: <Your Name> — <Algorithm>`).
   - In the PR description, briefly explain your retrieval algorithm.
   - Wait ~30–60 seconds: GitHub Actions will run your `retrieve.py` and **post your score table directly as a comment on your PR**. *(For first-time contributors, a maintainer may need to click **Approve and run** once before the check starts.)*
   - Pushing new commits to the same PR branch automatically re-runs evaluation and updates the score comment.

---

## Rules
- **Only modify `retrieve.py`** in your PR (do not touch `data/`, `run_eval.py`, `score.py`, or `.github/`).
- **Pure Python standard library only** — no LLM APIs, no external API calls, no extra packages.
- Ground-truth supporting paragraph IDs and answers are **not** in this repository and are stored securely in CI.

## Ideas to Beat the Baseline
- Iterative / multi-hop query expansion (extract entities, capitalized phrases, or high-IDF terms from top-1/top-2 paragraphs and retrieve again)
- Paragraph-to-paragraph similarity / entity-overlap graph + Personalized PageRank (PPR)
- Pseudo-relevance feedback (RM3)
- Reciprocal Rank Fusion (RRF) across hops & lexical features (BM25 + title boost + bigram match)
