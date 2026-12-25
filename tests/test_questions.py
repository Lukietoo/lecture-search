import json
from pathlib import Path

QUESTIONS = json.loads((Path(__file__).parents[1] / "eval" / "questions.json").read_text())


def test_questions_split_by_lecture():
    sets = {s: [q for q in QUESTIONS if q["set"] == s] for s in ("tune", "held-out", "fresh", "final")}
    assert len(sets["tune"]) == len(sets["held-out"]) == 30 and len(sets["fresh"]) == len(sets["final"]) == 40
    lectures = [{q["lecture"] for q in s} for s in sets.values()]
    assert sum(map(len, lectures)) == len(set.union(*lectures))
    assert len({q["question"] for q in QUESTIONS}) == 140


def test_added_answers_are_not_already_listed():
    for q in QUESTIONS:
        assert all(abs(a - b) > 30 for a in q.get("also_right", []) for b in q["answer_starts"]), q["question"]
