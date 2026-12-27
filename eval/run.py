"""Score search on questions with known answers.

A result is right if it starts within 30 seconds of a place where the lecture starts answering.
Those places were written down before any search ran, and some were missed. So the first results of
several methods were pooled and read without saying which method found them, and the ones that do
answer the question are in "also_right". The "judged" numbers count those too.
Usage: python eval/run.py --library library [--set held-out|fresh] [--misses]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lecture_search import library, reader
from lecture_search.cli import clock
from lecture_search.search import SIZE, Embedder, bm25, search, searchable

QUESTIONS = Path(__file__).with_name("questions.json")


def by_score(score, recordings, top=3):
    """Best passages by one score, skipping overlaps, as `search` does."""
    everything = [(r, p) for r in recordings for p in r["passages"]]
    scores, kept = score(everything), []
    for i in np.argsort(-scores, kind="stable"):
        r, p = everything[i]
        if scores[i] > 0 and all(r["name"] != k["recording"] or p["start"] >= k["end"] or k["start"] >= p["end"] for k in kept):
            kept.append({"recording": r["name"], "start": p["start"], "end": p["end"]})
        if len(kept) == top:
            break
    return kept


def is_right(start, question, judged=False):
    return (any(abs(start - a) <= 30 for a in question["answer_starts"])
            or judged and any(abs(start - a) <= 1 for a in question.get("also_right", [])))


def add_up(row, starts, question):
    for i, judged in ((0, False), (2, True)):
        right = [is_right(s, question, judged) for s in starts]
        row[i] += bool(right and right[0])
        row[i + 1] += any(right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default="library")
    parser.add_argument("--set", choices=["tune", "held-out", "fresh", "final"], default="tune")
    parser.add_argument("--course", action="store_true", help="search all lectures at once, not only the right one")
    parser.add_argument("--misses", action="store_true", help="list the questions that were missed")
    parser.add_argument("--reader", action="store_true", help="also score with the language model, some seconds per question")
    args = parser.parse_args()

    folders = {p.parent.name for p in Path(args.library).glob("*/vectors.npy")}
    embedder = Embedder()
    library.refresh(args.library, SIZE, lambda: embedder)
    methods = {
        "keywords": lambda q, rs: by_score(lambda all: bm25(q, [searchable(p) for _, p in all]), rs),
        "meaning": lambda q, rs: by_score(lambda _: np.concatenate([r["vectors"] for r in rs]) @ embedder.query(q), rs),
        "search": lambda q, rs: search(q, rs, embedder, top=3),
    }
    if args.reader:
        model = reader.Reader(reader.find(download=True))
        methods["reader"] = lambda q, rs: search(q, rs, embedder, top=3, reader=model)
    tally = {m: [0] * 4 for m in methods}
    loaded, total = {}, 0
    whole = library.load(args.library) if args.course else None
    for q in json.loads(QUESTIONS.read_text()):
        if q["set"] != args.set:
            continue
        n = q["lecture"]
        if n not in loaded:
            match = [f for f in folders if f"lecture-{n}-" in f]
            if not match:
                raise SystemExit(f"Lecture {n} is not in {args.library}")
            loaded[n] = library.load(args.library, match[0])[0]
        total += 1
        for name, method in methods.items():
            starts = [h["start"] if h["recording"] == loaded[n]["name"] else -99 for h in method(q["question"], whole or [loaded[n]])]
            add_up(tally[name], starts, q)
            if args.misses and name == "search" and not (starts and is_right(starts[0], q, judged=True)):
                print(f"L{n} {q['question']!r}: want {[clock(a) for a in q['answer_starts']]}, got {[clock(s) for s in starts]}")
    print(f"{args.set}, {total} questions")
    for name, row in tally.items():
        print(f"  {name:10} first {row[0]:2}  top three {row[1]:2}   judged: first {row[2]:2}  top three {row[3]:2}")


if __name__ == "__main__":
    main()
