"""Find the moment that answers a question: keyword match and meaning match, combined."""
import math
import re
from collections import Counter

import numpy as np

from .reader import CHOICES, WEIGHT
from .wordtable import WordTable

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
WEAK = 0.58    # below this, nothing is close in meaning
UNSURE = 0.65  # between the two, the word table decides. Set on 72 real and 72 unrelated questions
WORDS_WEAK = 0.48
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


def combine(meaning, keywords, weight=0.05):
    """Meaning decides, and a keyword match tips the balance. The weight was set on eval/questions.json."""
    best = keywords.max() if len(keywords) else 0
    return meaning + weight * keywords / best if best else meaning


class Embedder:
    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(MODEL)
        self.table = WordTable()

    def documents(self, texts):
        return np.array(list(self.model.embed(texts)), dtype=np.float32)

    def query(self, text):
        return np.array(next(iter(self.model.embed([QUERY_PREFIX + text]))), dtype=np.float32)

    def words_match(self, question, texts):
        """How close the nearest text is by word meanings alone."""
        return float((self.table.documents(texts) @ self.table.documents([question])[0]).max())


def search(question, recordings, embedder, top=5, reader=None):
    """Best passages first, across all recordings. Passages that overlap a better one are dropped.

    Results are marked weak when nothing is close in meaning and no passage has most of the words.
    With a reader (see reader.py), a language model reads the best ones and has a say in their order.
    """
    everything = [(r, p) for r in recordings for p in r["passages"]]
    if not tokens(question) or not everything:
        return []
    meaning = np.concatenate([r["vectors"] for r in recordings]) @ embedder.query(question)
    texts = [searchable(p) for _, p in everything]
    combined = combine(meaning, bm25(question, texts))
    words = set(tokens(question))
    closest = meaning.max()
    weak = bool(closest < UNSURE) and not any(len(words & set(tokens(t))) > len(words) / 2 for t in texts)
    if weak and closest >= WEAK:
        weak = embedder.words_match(question, [p["text"] for _, p in everything]) < WORDS_WEAK
    results = []
    for i in np.argsort(-combined, kind="stable"):
        r, p = everything[i]
        if any(r["name"] == k["recording"] and p["start"] < k["end"] and k["start"] < p["end"] for k in results):
            continue
        results.append({"recording": r["name"], "start": p["start"], "end": p["end"], "text": p["text"],
                        "board": p.get("board", []), "score": float(combined[i]), "weak": weak})
        if len(results) == max(top, CHOICES if reader else 0):
            break
    if reader and not weak:
        for r, chance in zip(results, reader.choose(question, [r["text"] for r in results[:CHOICES]])):
            r["score"] += WEIGHT * float(chance)
        results.sort(key=lambda r: -r["score"])
    return results[:top]


def searchable(passage):
    return " ".join([passage["text"], *passage.get("board", [])])
