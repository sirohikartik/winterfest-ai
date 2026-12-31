"""
Demo submission: Pure-Python Iterative Multi-Hop BM25 + Title Boost + RRF.

Strategy:
  1. Build a fast inverted index over all passages in `setup()` (with separate
     title and body token counts for title boosting).
  2. Hop 1: Retrieve top-M passages for the original query with BM25 + title boost.
  3. Hop 2 & Hop 3: Expand the query with high-IDF terms and capitalized entity
     phrases extracted from the newly discovered top passages, then re-retrieve.
  4. Fuse ranked lists across all hops using Reciprocal Rank Fusion (RRF).

Pure Python stdlib only — zero external dependencies, zero LLM APIs.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'-]+(?:\s+[A-Z][a-zA-Z0-9'-]+)*\b")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "did", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "his", "how",
    "in", "is", "it", "its", "of", "on", "or", "she", "that", "the", "their",
    "there", "they", "this", "to", "was", "were", "what", "when", "where",
    "which", "who", "whom", "why", "with", "would",
}

_INDEX: dict | None = None


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def setup(paragraphs: list[dict]) -> None:
    """Pre-index all passages with an inverted index and IDF weights."""
    global _INDEX
    doc_ids: list[int] = []
    doc_texts: list[str] = []
    doc_titles: list[str] = []
    doc_lens: list[int] = []
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    df: Counter[str] = Counter()

    for idx, p in enumerate(paragraphs):
        title = p.get("title", "") or ""
        text = p.get("text", "") or ""
        title_tf = Counter(_tokenize(title))
        body_tf = Counter(_tokenize(text))

        # Boost title matches 2.2x compared to body matches
        weighted_tf: dict[str, float] = dict(body_tf)
        for term, cnt in title_tf.items():
            weighted_tf[term] = weighted_tf.get(term, 0.0) + 2.2 * cnt

        doc_ids.append(int(p["id"]))
        doc_titles.append(title)
        doc_texts.append(text)
        doc_lens.append(max(sum(body_tf.values()) + len(title_tf), 1))

        for term, w in weighted_tf.items():
            postings[term].append((idx, w))
            df[term] += 1

    n_docs = len(doc_ids)
    avgdl = (sum(doc_lens) / n_docs) if n_docs else 1.0
    idf = {
        term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }

    _INDEX = {
        "doc_ids": doc_ids,
        "doc_titles": doc_titles,
        "doc_texts": doc_texts,
        "doc_lens": doc_lens,
        "avgdl": avgdl,
        "postings": postings,
        "idf": idf,
    }


def _bm25_search(query_weights: dict[str, float], top_m: int) -> list[int]:
    """Return top_m internal doc indices using weighted BM25 over the inverted index."""
    assert _INDEX is not None
    postings = _INDEX["postings"]
    idf = _INDEX["idf"]
    doc_lens = _INDEX["doc_lens"]
    avgdl = _INDEX["avgdl"]

    k1 = 1.4
    b = 0.72
    scores: dict[int, float] = defaultdict(float)

    for term, qw in query_weights.items():
        plist = postings.get(term)
        if not plist:
            continue
        term_idf = idf[term]
        for idx, tf in plist:
            denom = tf + k1 * (1.0 - b + b * (doc_lens[idx] / avgdl))
            scores[idx] += qw * term_idf * (tf * (k1 + 1.0)) / denom

    ranked = sorted(scores.items(), key=lambda x: (-x[1], _INDEX["doc_ids"][x[0]]))
    return [idx for idx, _ in ranked[:top_m]]


def _extract_expansion_terms(doc_indices: list[int], seen_terms: set[str], max_terms: int = 12) -> dict[str, float]:
    """Pull high-IDF tokens and entity-title tokens from retrieved passages for the next hop."""
    assert _INDEX is not None
    idf = _INDEX["idf"]
    term_scores: Counter[str] = Counter()

    for rank, idx in enumerate(doc_indices):
        rank_decay = 1.0 / (1.0 + 0.5 * rank)
        title = _INDEX["doc_titles"][idx]
        text = _INDEX["doc_texts"][idx]

        # Prioritize capitalized entity spans inside the passage text
        for span in _ENTITY_RE.findall(text):
            for tok in _tokenize(span):
                if tok not in seen_terms and tok in idf:
                    term_scores[tok] += 1.6 * rank_decay * idf[tok]

        # Include title terms as potential bridge entities
        for tok in _tokenize(title):
            if tok not in seen_terms and tok in idf:
                term_scores[tok] += 1.2 * rank_decay * idf[tok]

    best = term_scores.most_common(max_terms)
    if not best:
        return {}
    max_val = best[0][1] or 1.0
    return {term: 0.45 * (val / max_val) for term, val in best}


def _rrf_fuse(rankings: list[tuple[list[int], float]], rrf_k: int = 20) -> list[int]:
    """Combine multiple ranked doc-index lists using weighted Reciprocal Rank Fusion."""
    fused: dict[int, float] = defaultdict(float)
    for ranking, weight in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] += weight / (rrf_k + rank + 1)
    assert _INDEX is not None
    return [idx for idx, _ in sorted(fused.items(), key=lambda x: (-x[1], _INDEX["doc_ids"][x[0]]))]


def retrieve(query: str, paragraphs: list[dict], k: int = 10) -> list[int]:
    """
    3-hop iterative BM25 retrieval fused with Reciprocal Rank Fusion.
    """
    if _INDEX is None:
        setup(paragraphs)

    assert _INDEX is not None
    q_tokens = _tokenize(query)
    if not q_tokens or k <= 0:
        return []

    base_q: dict[str, float] = dict(Counter(q_tokens))
    # Give capitalized query entities a gentle boost
    for span in _ENTITY_RE.findall(query):
        for tok in _tokenize(span):
            if tok in base_q:
                base_q[tok] += 0.5

    # Hop 1: initial retrieval from the original query
    hop1 = _bm25_search(base_q, top_m=25)
    seen_terms = set(base_q.keys())

    # Hop 2: expand using bridge entities from top Hop-1 passages
    exp2 = _extract_expansion_terms(hop1[:3], seen_terms, max_terms=14)
    q2 = dict(base_q)
    for t, w in exp2.items():
        q2[t] = q2.get(t, 0.0) + w
    hop2 = _bm25_search(q2, top_m=25)

    # Hop 3: expand using newly surfaced Hop-2 passages
    seen_terms.update(exp2.keys())
    new_hop2 = [idx for idx in hop2 if idx not in set(hop1[:2])][:3]
    exp3 = _extract_expansion_terms(new_hop2, seen_terms, max_terms=14)
    q3 = dict(q2)
    for t, w in exp3.items():
        q3[t] = q3.get(t, 0.0) + 0.85 * w
    hop3 = _bm25_search(q3, top_m=25)

    fused_indices = _rrf_fuse([(hop1, 1.2), (hop2, 1.0), (hop3, 0.85)], rrf_k=20)
    top = [_INDEX["doc_ids"][idx] for idx in fused_indices[:k]]

    if len(top) < k:
        seen = set(top)
        for doc_id in _INDEX["doc_ids"]:
            if doc_id not in seen:
                top.append(doc_id)
                if len(top) >= k:
                    break

    return top
