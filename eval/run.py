"""Score search on questions with known answers.

A result is right if it starts within 30 seconds of a place where the lecture starts answering.
Usage: python eval/run.py --library library [--set held-out|fresh] [--misses]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lecture_search import library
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default="library")
    parser.add_argument("--set", choices=["tune", "held-out", "fresh"], default="tune")
    parser.add_argument("--course", action="store_true", help="search all lectures at once, not only the right one")
    parser.add_argument("--misses", action="store_true", help="list the questions that were missed")
    args = parser.parse_args()

    folders = {p.parent.name for p in Path(args.library).glob("*/vectors.npy")}
    embedder = Embedder()
    methods = {
        "keywords": lambda q, r: by_score(bm25(q, [p["text"] for p in r["passages"]]), r["passages"]),
        "meaning": lambda q, r: by_score(r["vectors"] @ embedder.query(q), r["passages"]),
        "search": lambda q, r: search(q, [r], embedder, top=3),
    }
    tally = {m: [0, 0] for m in methods}
    loaded, total, whole, course = {}, 0, None, [0, 0]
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
            right = [any(abs(s - a) <= 30 for a in q["answer_starts"]) for s in starts]
            tally[name][0] += bool(right and right[0])
            tally[name][1] += any(right)
            if args.misses and name == "search" and not (right and right[0]):
                print(f"L{n} {q['question']!r}: want {[clock(a) for a in q['answer_starts']]}, got {[clock(s) for s in starts]}")
        if args.course:
            whole = library.load(args.library) if whole is None else whole
            hits = search(q["question"], whole, embedder, top=3)
            right = [h["recording"] == loaded[n]["name"] and any(abs(h["start"] - a) <= 30 for a in q["answer_starts"])
                     for h in hits]
            course[0] += bool(right and right[0])
            course[1] += any(right)
    print(f"{args.set}, {total} questions")
    for name, (first, three) in tally.items():
        print(f"  {name:10} first {first:2}  top three {three:2}")
    if args.course:
        print(f"  {'course':10} first {course[0]:2}  top three {course[1]:2}")


if __name__ == "__main__":
    main()
