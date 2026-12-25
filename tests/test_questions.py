import json
from pathlib import Path

QUESTIONS = json.loads((Path(__file__).parents[1] / "eval" / "questions.json").read_text())


def test_sixty_questions_split_by_lecture():
    sets = {s: [q for q in QUESTIONS if q["set"] == s] for s in ("tune", "held-out")}
    assert len(sets["tune"]) == len(sets["held-out"]) == 30
    assert not {q["lecture"] for q in sets["tune"]} & {q["lecture"] for q in sets["held-out"]}
    assert len({q["question"] for q in QUESTIONS}) == 60
