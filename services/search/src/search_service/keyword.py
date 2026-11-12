"""Keyword (BM25) search over the indexed chunks, for hybrid retrieval.

Vector search alone misses narrow questions about long list-like pages: "What is
NCU's NIRF ranking?" against a page of twenty accreditations. A keyword match on
a rare word like "NIRF" finds it directly.

The index is rebuilt in memory whenever the set of chunks changes (ids + content
hashes), so admin uploads, deletes and re-indexes are picked up on the next query.
"""

import hashlib
import math
import re
import threading
from collections import Counter

# Question words and glue only ("s"/"t" are left over from "NCU's", "don't").
# Words like "NCU" stay in the index; `search` ignores any query word found in
# more than half the chunks, so they never make a chunk a keyword hit on their own.
STOPWORDS = frozenset(
    """a an the of to in for on and or is are was were be been by with at from as it its
    this that these those what which who whom when where why how do does did can could
    i my me we our you your there any about get much many will would should s t""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-case Latin letters and digits; other scripts (e.g. Hindi) give no
    tokens, so such questions fall back to vector search alone."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.ids = ids
        self._docs = [Counter(tokenize(t)) for t in texts]
        self._lens = [sum(d.values()) for d in self._docs]
        self._avg = (sum(self._lens) / len(self._lens)) if self._lens else 0.0
        n = len(texts)
        self._df = Counter(word for doc in self._docs for word in doc)
        self._idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in self._df.items()}
        self._k1, self._b = k1, b

    def search(self, query: str, n: int) -> list[tuple[str, float]]:
        """Best `n` (id, score) pairs with a score above 0, best first."""
        # Words in more than half the chunks ("ncu", "fee") say little about which
        # chunk is relevant; matching only those must not count as a keyword hit.
        half = len(self._docs) / 2
        words = [w for w in tokenize(query) if 0 < self._df.get(w, 0) <= half]
        if not words or n <= 0 or not self._avg:
            return []
        scored = []
        for cid, doc, length in zip(self.ids, self._docs, self._lens, strict=True):
            score = 0.0
            norm = self._k1 * (1 - self._b + self._b * length / self._avg)
            for w in words:
                tf = doc.get(w)
                if tf:
                    score += self._idf[w] * tf * (self._k1 + 1) / (tf + norm)
            if score > 0:
                scored.append((cid, score))
        scored.sort(key=lambda x: -x[1])
        return scored[:n]


class KeywordIndex:
    """BM25 over (id, content_hash, text) rows, rebuilt when the rows change."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._signature: str | None = None
        self._bm25: BM25 | None = None

    def search(self, rows: list[tuple[str, str, str]], query: str, n: int):
        signature = hashlib.sha256(
            "\n".join(f"{i}\t{h}" for i, h, _ in sorted(rows)).encode()
        ).hexdigest()
        with self._lock:
            if signature != self._signature or self._bm25 is None:
                self._bm25 = BM25([r[0] for r in rows], [r[2] for r in rows])
                self._signature = signature
            bm25 = self._bm25
        return bm25.search(query, n)
