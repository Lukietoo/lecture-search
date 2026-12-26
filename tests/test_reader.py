import threading

import numpy as np

from lecture_search import reader


class FakeModel:
    """Likes the excerpt about water, leans toward A, and remembers which thread it runs on."""
    threads = set()

    def __init__(self, folder):
        self.threads.add(threading.get_ident())

    def scores(self, prompts, words):
        self.threads.add(threading.get_ident())
        return [np.array([(3.0 if f"{w}. water" in p else 0.0) + (w == "A") for w in words]) for p in prompts]


def test_the_choice_adds_up_to_one_and_does_not_depend_on_the_order(monkeypatch):
    monkeypatch.setattr(reader, "OnMac", FakeModel)
    monkeypatch.setattr(reader, "OnProcessor", FakeModel)
    model, texts = reader.Reader("nowhere"), ["sun", "water", "soil"]
    chances = model.choose("when do I water", texts)
    assert abs(chances.sum() - 1) < 1e-9 and chances.argmax() == 1
    assert np.allclose(model.choose("when do I water", texts[::-1]), chances[::-1])


def test_every_question_runs_on_the_same_thread(monkeypatch):
    monkeypatch.setattr(reader, "OnMac", FakeModel)
    monkeypatch.setattr(reader, "OnProcessor", FakeModel)
    FakeModel.threads = set()
    model = reader.Reader("nowhere")
    asking = [threading.Thread(target=model.choose, args=("q", ["sun", "water"])) for _ in range(4)]
    for t in asking: t.start()
    for t in asking: t.join()
    assert len(FakeModel.threads) == 1 and threading.get_ident() not in FakeModel.threads
