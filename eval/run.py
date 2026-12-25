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
from lecture_search.search import Embedder, bm25, search

QUESTIONS = Path(__file__).with_name("questions.json")


def by_score(scores, passages, top=3):
    """Best passages by one score, skipping overlaps, as `search` does."""
    kept = []
    for i in np.argsort(-scores, kind="stable"):
        p = passages[i]
        if scores[i] > 0 and all(p["start"] >= k["end"] or k["start"] >= p["end"] for k in kept):
            kept.append(p)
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
    methods = {
        "keywords": lambda q, r: by_score(bm25(q, [p["text"] for p in r["passages"]]), r["passages"]),
        "meaning": lambda q, r: by_score(r["vectors"] @ embedder.query(q), r["passages"]),
        "search": lambda q, r: search(q, [r], embedder, top=3),
    }
    if args.reader:
        model = reader.Reader(reader.find(download=True))
        methods["reader"] = lambda q, r: search(q, [r], embedder, top=3, reader=model)
    tally = {m: [0] * 4 for m in methods}
    loaded, total, whole, course = {}, 0, None, [0] * 4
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
            starts = [r["start"] for r in method(q["question"], loaded[n])]
            add_up(tally[name], starts, q)
            if args.misses and name == "search" and not (starts and is_right(starts[0], q, judged=True)):
                print(f"L{n} {q['question']!r}: want {[clock(a) for a in q['answer_starts']]}, got {[clock(s) for s in starts]}")
        if args.course:
            whole = library.load(args.library) if whole is None else whole
            hits = search(q["question"], whole, embedder, top=3)
            add_up(course, [h["start"] if h["recording"] == loaded[n]["name"] else -99 for h in hits], q)
    print(f"{args.set}, {total} questions")
    for name, row in [*tally.items(), *([("course", course)] if args.course else [])]:
        print(f"  {name:10} first {row[0]:2}  top three {row[1]:2}   judged: first {row[2]:2}  top three {row[3]:2}")


if __name__ == "__main__":
    main()
