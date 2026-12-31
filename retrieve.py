"""
Starter retrieval implementation (pure-Python BM25 baseline).

Your task:
  Implement `retrieve(query, paragraphs, k)` to return the top-`k` paragraph
  IDs (most relevant first) needed to answer a 3-hop question.

Rules:
  - Pure Python stdlib only (no paid LLM APIs, no external API calls).
  - You may optionally customize `setup(paragraphs)` to pre-index the corpus
    once before evaluation begins.
  - Only edit `retrieve.py` in your PR.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Simple in-memory index populated once by setup() (CI smoke test)
_INDEX: dict | None = None


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def setup(paragraphs: list[dict]) -> None:
    """
    Optional one-time indexing hook called before the query loop.

    Each item in `paragraphs` is:
        {"id": int, "title": str, "text": str}
    """
    global _INDEX
    doc_ids: list[int] = []
    doc_tfs: list[Counter[str]] = []
    doc_lens: list[int] = []
    df: Counter[str] = Counter()

    for p in paragraphs:
        tokens = _tokenize(f"{p.get('title', '')} {p.get('text', '')}")
        tf = Counter(tokens)
        doc_ids.append(int(p["id"]))
        doc_tfs.append(tf)
        doc_lens.append(len(tokens))
        for term in tf:
            df[term] += 1

    n_docs = len(doc_ids)
    avgdl = (sum(doc_lens) / n_docs) if n_docs else 1.0
    idf = {term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    _INDEX = {
        "doc_ids": doc_ids,
        "doc_tfs": doc_tfs,
        "doc_lens": doc_lens,
        "avgdl": avgdl,
        "idf": idf,
    }


def retrieve(query: str, paragraphs: list[dict], k: int = 10) -> list[int]:
    """
    Return the top-`k` paragraph IDs (ints, ordered most-to-least relevant)
    for answering the given 3-hop `query`.
    """
    if _INDEX is None:
        setup(paragraphs)

    assert _INDEX is not None
    q_tokens = _tokenize(query)
    if not q_tokens or k <= 0:
        return []

    k1 = 1.5
    b = 0.75
    doc_ids = _INDEX["doc_ids"]
    doc_tfs = _INDEX["doc_tfs"]
    doc_lens = _INDEX["doc_lens"]
    avgdl = _INDEX["avgdl"]
    idf = _INDEX["idf"]

    scores: list[tuple[float, int]] = []
    for doc_id, tf, dl in zip(doc_ids, doc_tfs, doc_lens):
        score = 0.0
        denom_base = k1 * (1.0 - b + b * (dl / avgdl))
        for term in q_tokens:
            freq = tf.get(term)
            if not freq:
                continue
            term_idf = idf.get(term, 0.0)
            score += term_idf * (freq * (k1 + 1.0)) / (freq + denom_base)
        if score > 0.0:
            scores.append((score, doc_id))

    scores.sort(key=lambda x: (-x[0], x[1]))
    top = [doc_id for _, doc_id in scores[:k]]

    # Pad deterministically if fewer than k docs had non-zero lexical overlap
    if len(top) < k:
        seen = set(top)
        for doc_id in doc_ids:
            if doc_id not in seen:
                top.append(doc_id)
                if len(top) >= k:
                    break

    return top
