"""Make lecture_search/questions.npz, the small question model of the exported page.

A small search model (bge-small) turns a question into 384 numbers. This finds one vector per word piece so that
their sum points the same way, learned from 140,000 public questions (Natural Questions and SQuAD).
The passages keep that model's own vectors, squeezed to the same 128 directions.
Needs `pip install scipy pyarrow` and about 15 minutes. Usage: python eval/train_web_model.py
"""
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet
from huggingface_hub import hf_hub_download
from scipy.sparse import csr_matrix

from fastembed import TextEmbedding

from lecture_search.wordtable import SMALL, WordTable

OUT = Path(__file__).parents[1] / "lecture_search" / "questions.npz"
PREFIX = "Represent this sentence for searching relevant passages: "  # what this model expects before a question
QUESTIONS, SIZE, PULL, ROUNDS = 140_000, 128, .003, 30  # PULL: how strongly rare pieces stay near their starting point


def questions():
    found = []
    for name in ("natural-questions", "squad"):
        path = hf_hub_download(f"sentence-transformers/{name}", "pair/train-00000-of-00001.parquet", repo_type="dataset")
        found += sorted(set(parquet.read_table(path).column(0).to_pylist()))
    random.seed(1)
    random.shuffle(found)
    return found[:QUESTIONS]


def shares(texts, words):
    """One row per text: the share of each word piece in it."""
    rows, columns, values = [], [], []
    for row, code in enumerate(words.tokenizer.encode_batch(texts, add_special_tokens=False)):
        ids = [i for i in code.ids if i != words.unknown]
        rows += [row] * len(ids)
        columns += ids
        values += [1 / len(ids)] * len(ids)
    return csr_matrix((np.array(values, np.float32), (rows, columns)), (len(texts), len(words.table)))


def fit(x, y, start):
    """Least squares by conjugate gradients, starting from the general word table mapped onto the small model."""
    mapped = x @ start
    start = start @ np.linalg.solve(mapped.T @ mapped + .1 * np.eye(start.shape[1]), mapped.T @ y)
    left = x.T @ (y - x @ start)
    change, scale = np.zeros_like(left), np.asarray(x.multiply(x).sum(0)).ravel()[:, None] + PULL
    z = left / scale
    step, size = z.copy(), (left * z).sum(0)
    for _ in range(ROUNDS):
        pushed = x.T @ (x @ step) + PULL * step
        far = size / np.maximum((step * pushed).sum(0), 1e-20)
        change += far * step
        left -= far * pushed
        z = left / scale
        step, size = z + (left * z).sum(0) / np.maximum(size, 1e-20) * step, (left * z).sum(0)
    return start + change


def main():
    words, model, texts = WordTable(), TextEmbedding(SMALL), questions()
    y = np.array(list(model.embed([PREFIX + t for t in texts], batch_size=128)), np.float32)
    x = shares(texts, words)
    pieces = fit(x, y, words.table * np.float32(words.scale))
    guesses = x @ pieces
    turn = np.linalg.eigh(guesses.T @ guesses)[1][:, ::-1][:, :SIZE].astype(np.float32)
    table = pieces @ turn
    top = np.percentile(np.abs(table), 99.99)
    np.savez_compressed(OUT, table=np.round(np.clip(table / top, -1, 1) * 127).astype(np.int8), turn=turn)


if __name__ == "__main__":
    main()
