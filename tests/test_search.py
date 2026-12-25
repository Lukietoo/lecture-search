import json
import threading
import urllib.request

import numpy as np
import pytest

from lecture_search import library
from lecture_search.passages import passages, sentences
from lecture_search.search import bm25, combine, search
from lecture_search.server import byte_range, make_server


def words(text, gap=0.5):
    return [[i * gap, i * gap + 0.4, " " + w] for i, w in enumerate(text.split())]


class FakeEmbedder:
    """Counts a few known words, so results do not need a model download."""
    vocabulary = ["row", "column", "dog"]

    def documents(self, texts):
        return np.array([[t.lower().count(v) for v in self.vocabulary] for t in texts], dtype=np.float32)

    def query(self, text):
        return self.documents([text])[0]


def test_sentences_split_on_punctuation_and_keep_times():
    s = sentences(words("One two. Three four? Five"))
    assert [x["text"] for x in s] == ["One two.", "Three four?", "Five"]
    assert s[1]["start"] == 1.0 and s[1]["end"] == 1.9


def test_long_run_without_punctuation_is_cut():
    assert len(sentences(words("a " * 100), max_words=40)) == 3


def test_passages_start_on_sentences_and_cover_everything():
    s = sentences(words("Here is a sentence. " * 100))
    p = passages(s, seconds=20, step_seconds=8)
    starts = {x["start"] for x in s}
    assert all(x["start"] in starts for x in p)
    covered = {i for x in p for i in range(x["first"], x["last"] + 1)}
    assert covered == set(range(len(s)))


def test_one_sentence_longer_than_a_passage_is_kept():
    p = passages([{"start": 0, "end": 90, "text": "long"}], seconds=40)
    assert len(p) == 1 and p[0]["end"] == 90


def test_keyword_score_prefers_the_rare_word():
    scores = bm25("the pivot", ["the row the row", "a pivot here", "the the the"])
    assert scores.argmax() == 1 and scores[0] == 0


def test_keywords_only_tip_the_balance():
    meaning = np.array([0.70, 0.68, 0.40])
    assert combine(meaning, np.zeros(3)).argmax() == 0
    assert combine(meaning, np.array([0, 5.0, 0])).argmax() == 1
    assert combine(meaning, np.array([0, 0, 5.0])).argmax() == 0


def test_search_ranks_and_drops_overlaps():
    p = [{"start": 0, "end": 10, "text": "row row"}, {"start": 5, "end": 15, "text": "row column"},
         {"start": 20, "end": 30, "text": "dog"}]
    e = FakeEmbedder()
    r = search("row", p, e.documents([x["text"] for x in p]), e)
    assert r[0]["start"] == 0
    assert all(x["start"] != 5 for x in r)


@pytest.mark.parametrize("question", ["", "   ", "?!", "what is the"])
def test_empty_questions_return_nothing(question):
    p = [{"start": 0, "end": 1, "text": "row"}]
    e = FakeEmbedder()
    assert search(question, p, e.documents(["row"]), e) == []


@pytest.mark.parametrize("header,expected", [
    (None, None), ("bytes=-", None), ("bytes=0-", (0, 99)), ("bytes=10-19", (10, 19)),
    ("bytes=90-500", (90, 99)), ("bytes=-10", (90, 99)), ("nonsense", None)])
def test_byte_range(header, expected):
    assert byte_range(header, 100) == expected


def test_add_load_and_serve(tmp_path):
    media = tmp_path / "My Talk.mp4"
    media.write_bytes(bytes(range(100)))
    e = FakeEmbedder()
    library.add(tmp_path / "lib", media, words("The row picture. " * 20 + "The dog barks. " * 40), e)
    recording = library.load(tmp_path / "lib")
    assert recording["name"] == "my-talk"
    server = make_server(recording, e, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        hits = json.load(urllib.request.urlopen(base + "/search?q=dog"))
        assert "dog" in hits[0]["text"]
        request = urllib.request.Request(base + "/media", headers={"Range": "bytes=10-14"})
        with urllib.request.urlopen(request) as r:
            assert r.status == 206 and r.read() == bytes([10, 11, 12, 13, 14])
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/etc/passwd")
    finally:
        server.shutdown()


def test_index_can_be_rebuilt_from_the_transcript(tmp_path):
    folder = library.add(tmp_path, tmp_path / "x.mp4", words("The row picture. " * 30), FakeEmbedder())
    (folder / "vectors.npy").unlink()
    library.index(folder, FakeEmbedder())
    assert len(library.load(tmp_path)["vectors"]) == len(library.load(tmp_path)["passages"])


def test_no_speech_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        library.add(tmp_path, tmp_path / "x.mp4", [], FakeEmbedder())
