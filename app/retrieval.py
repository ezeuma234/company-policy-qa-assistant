"""Step 2 + 3 - Index and retrieve.

We use BM25, a classic keyword-scoring formula, over the policy sections. It is kept
in memory (48 sections), needs no extra libraries and no model download, and every
score can be explained. Trade-off: it matches words, not meanings (see README,
"Known limitations" - dense embeddings are the natural upgrade).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from .ingest import Section

STOPWORDS = frozenset(
    """a an and or of to in on at for from by with is are was were be been am do does did
    i me my we our you your it its this that these those how what when where which who whom
    why can could should would will may might if as than then so any much many there their
    they them he she his her up out about into no not per also just get got""".split()
)

# A number like "70,000" stays ONE token (otherwise "000" would match every amount in every policy).
TOKEN_RE = re.compile(r"\d+(?:,\d{3})+|[a-z0-9]+")


def stem(token: str) -> str:
    """Very light stemmer so that 'claims'/'claim' or 'submitted'/'submit' match."""
    if any(ch.isdigit() for ch in token):
        return token  # numbers such as "70,000" are never stemmed
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if len(token) > 5 and token.endswith("al"):
        token = token[:-2]  # "approval" -> "approv", same as "approved"/"approve"
    if len(token) > 3 and token[-1] == token[-2] and token[-1] not in "aeiouls":
        token = token[:-1]  # "submitt" -> "submit"
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]  # "leave"/"leaves" -> "leav"
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75):
        self.sections = sections
        self.k1, self.b = k1, b
        self._docs = [Counter(tokenize(s.search_text)) for s in sections]
        self._lengths = [sum(c.values()) for c in self._docs]
        self._avg_len = sum(self._lengths) / len(self._lengths)
        df: Counter[str] = Counter()
        for counts in self._docs:
            df.update(counts.keys())
        n = len(sections)
        # "+1" inside the log keeps every IDF positive (standard BM25+ style smoothing).
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, query_tokens: list[str], index: int) -> float:
        counts, length = self._docs[index], self._lengths[index]
        total = 0.0
        for t in query_tokens:
            tf = counts.get(t, 0)
            if tf == 0:
                continue
            norm = tf + self.k1 * (1 - self.b + self.b * length / self._avg_len)
            total += self._idf[t] * tf * (self.k1 + 1) / norm
        return total

    def search(self, query: str, k: int) -> list[tuple[Section, float]]:
        """Return up to k (section, score) pairs, best first. Sections with score 0 are dropped."""
        tokens = list(dict.fromkeys(tokenize(query)))  # unique, order kept
        if not tokens:
            return []
        scored = [(self.score(tokens, i), i) for i in range(len(self.sections))]
        scored = [(s, i) for s, i in scored if s > 0]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(self.sections[i], s) for s, i in scored[:k]]


class PolicyRetriever(BM25Retriever):
    """Small-to-big retrieval.

    1. Score every *section* with BM25 (precise matching).
    2. Rank the *documents* by the sum of their two best section scores.
    3. Hand the model the top N documents as complete sections, in reading order.

    Why: policy rules lean on their neighbours ("claims above NGN 50,000 ..." sits in
    a different section from "how to submit"), and one question often needs two
    policies (travel + expenses). Sections alone missed such answers in testing.
    """

    def __init__(self, sections: list[Section], top_docs: int = 3):
        super().__init__(sections)
        self.top_docs = top_docs

    def retrieve(self, query: str) -> list[Section]:
        hits = self.search(query, len(self.sections))
        if not hits:
            return []
        by_doc: dict[str, list[float]] = defaultdict(list)
        for section, score in hits:
            by_doc[section.doc_id].append(score)
        doc_score = {d: sum(sorted(v, reverse=True)[:2]) for d, v in by_doc.items()}
        chosen = sorted(doc_score, key=lambda d: (-doc_score[d], d))[: self.top_docs]
        out: list[Section] = []
        for doc_id in chosen:  # best document first, sections in reading order
            out.extend(s for s in self.sections if s.doc_id == doc_id)
        return out
