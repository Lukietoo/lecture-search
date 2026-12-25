"""Find the moment that answers a question: keyword match and meaning match, combined."""
import math
import re
from collections import Counter

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
STOP = set("a an and are as at be by do does for from how i in is it of on or that the this to "
           "was we what when where which who why will with you your did can he she they explain".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def bm25(query, docs, k1=1.5, b=0.75):
    """Classic keyword score of the query against every document."""
    counts = [Counter(tokens(d)) for d in docs]
    lengths = [sum(c.values()) for c in counts]
    average = sum(lengths) / max(len(lengths), 1) or 1
    scores = np.zeros(len(docs))
    for term in set(tokens(query)):
        found = sum(term in c for c in counts)
        if not found:
            continue
        idf = math.log(1 + (len(docs) - found + 0.5) / (found + 0.5))
        for i, c in enumerate(counts):
            tf = c[term]
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / average))
    return scores


def fuse(*score_lists, k=20):
    """Reciprocal rank fusion. Zero scores do not vote."""
    total = np.zeros(len(score_lists[0]))
    for scores in score_lists:
        for rank, i in enumerate(np.argsort(-np.asarray(scores), kind="stable")):
            if scores[i] > 0:
                total[i] += 1 / (k + rank + 1)
    return total


class Embedder:
    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(MODEL)

    def documents(self, texts):
        return np.array(list(self.model.embed(texts)), dtype=np.float32)

    def query(self, text):
        return np.array(next(iter(self.model.embed([QUERY_PREFIX + text]))), dtype=np.float32)


def search(question, passages, vectors, embedder, top=5):
    """Best passages first. Passages that overlap a better one are dropped."""
    if not tokens(question) or not passages:
        return []
    meaning = vectors @ embedder.query(question)
    combined = fuse(meaning, bm25(question, [p["text"] for p in passages]))
    results = []
    for i in np.argsort(-combined, kind="stable"):
        p = passages[i]
        if any(p["start"] < r["end"] and r["start"] < p["end"] for r in results):
            continue
        results.append({"start": p["start"], "end": p["end"], "text": p["text"], "score": float(combined[i])})
        if len(results) == top:
            break
    return results
