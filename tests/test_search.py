import json
import threading
import urllib.request

import numpy as np
import pytest

from lecture_search import library
from lecture_search.passages import passages, sentences
from lecture_search.search import bm25, combine, search
from lecture_search.server import byte_range, make_server
from lecture_search.shelf import Shelf


def words(text, gap=0.5):
    return [[i * gap, i * gap + 0.4, " " + w] for i, w in enumerate(text.split())]


class FakeEmbedder:
    """Counts a few known words, so results do not need a model download."""
    vocabulary = ["row", "column", "dog"]

    def documents(self, texts):
        return np.array([[t.lower().count(v) for v in self.vocabulary] for t in texts], dtype=np.float32)

    def query(self, text):
        return self.documents([text])[0]

    def words_match(self, question, texts):
        return 0.0


def recording(name, parts, embedder):
    return {"name": name, "passages": parts, "vectors": embedder.documents([p["text"] for p in parts])}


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
    r = search("row", [recording("a", p, e)], e)
    assert r[0]["start"] == 0
    assert all(x["start"] != 5 for x in r)


@pytest.mark.parametrize("question", ["", "   ", "?!", "what is the"])
def test_empty_questions_return_nothing(question):
    p = [{"start": 0, "end": 1, "text": "row"}]
    e = FakeEmbedder()
    assert search(question, [recording("a", p, e)], e) == []


def test_the_same_moment_in_two_recordings_is_not_an_overlap():
    e = FakeEmbedder()
    p = [{"start": 0, "end": 10, "text": "row"}]
    assert {r["recording"] for r in search("row", [recording("a", p, e), recording("b", p, e)], e)} == {"a", "b"}


def test_board_text_counts_as_a_keyword():
    e = FakeEmbedder()
    p = [{"start": 0, "end": 10, "text": "dog"}, {"start": 20, "end": 30, "text": "dog", "board": ["Permutation P"]}]
    assert search("permutation", [recording("a", p, e)], e)[0]["start"] == 20


def test_an_older_search_index_is_rebuilt_once(tmp_path):
    folder = make_library(tmp_path, tmp_path / "x.mp4", "The row picture. " * 30)
    np.save(folder / "vectors.npy", np.zeros((3, 2), np.float32))
    said = []
    library.refresh(tmp_path, 3, FakeEmbedder, said.append)
    assert len(said) == 1 and library.load(tmp_path)[0]["vectors"].shape[1] == 3
    library.refresh(tmp_path, 3, None, said.append)  # nothing left to do, so the model isn't even loaded
    assert len(said) == 1


def test_lecture_2_comes_before_lecture_14():
    assert sorted(["lecture-14", "lecture-2"], key=library.natural) == ["lecture-2", "lecture-14"]


@pytest.mark.parametrize("header,expected", [
    (None, None), ("bytes=-", None), ("bytes=0-", (0, 99)), ("bytes=10-19", (10, 19)),
    ("bytes=90-500", (90, 99)), ("bytes=-10", (90, 99)), ("nonsense", None), ("bytes=10-5", None)])
def test_byte_range(header, expected):
    assert byte_range(header, 100) == expected


def make_library(root, media, text):
    folder = library.add(root, media, words(text))
    library.index(folder, FakeEmbedder())
    return folder


def test_add_load_and_serve(tmp_path):
    media = tmp_path / "My Talk.mp4"
    media.write_bytes(bytes(range(100)))
    folder = make_library(tmp_path / "lib", media, "The row picture. " * 20 + "The dog barks. " * 40)
    (folder / "sheet.jpg").write_bytes(b"jpg")
    server = make_server(Shelf(library.load(tmp_path / "lib"), FakeEmbedder()), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert json.load(urllib.request.urlopen(base + "/course"))[0]["name"] == "my-talk"
        hits = json.load(urllib.request.urlopen(base + "/search?q=dog"))
        assert "dog" in hits[0]["text"] and hits[0]["lines"]
        request = urllib.request.Request(base + "/media/my-talk", headers={"Range": "bytes=10-14"})
        with urllib.request.urlopen(request) as r:
            assert r.status == 206 and r.read() == bytes([10, 11, 12, 13, 14])
        backwards = urllib.request.Request(base + "/media/my-talk", headers={"Range": "bytes=10-5"})
        with urllib.request.urlopen(backwards) as r:  # an invalid range is ignored
            assert r.status == 200 and r.read() == bytes(range(100))
        assert urllib.request.urlopen(base + "/files/my-talk/sheet.jpg").read() == b"jpg"
        for bad in ("/etc/passwd", "/media/nope", "/files/my-talk/transcript.json", "/files/my-talk/..%2F..%2Fx.jpg"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad)
        media.unlink()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/media/my-talk")
    finally:
        server.shutdown()


def test_index_can_be_rebuilt_from_the_transcript(tmp_path):
    folder = make_library(tmp_path, tmp_path / "x.mp4", "The row picture. " * 30)
    (folder / "vectors.npy").unlink()
    library.index(folder, FakeEmbedder())
    r = library.load(tmp_path)[0]
    assert len(r["vectors"]) == len(r["passages"])


def test_no_speech_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        library.add(tmp_path, tmp_path / "x.mp4", [])


def test_empty_library_says_what_to_do(tmp_path):
    with pytest.raises(SystemExit, match="add"):
        library.load(tmp_path)


def test_unrelated_questions_are_marked_weak():
    e = FakeEmbedder()
    one = [recording("a", [{"start": 0, "end": 10, "text": "row"}, {"start": 20, "end": 30, "text": "a pivot"}], e)]
    assert not search("row", one, e)[0]["weak"]
    assert search("sourdough bread", one, e)[0]["weak"]
    assert not search("pivot", one, e)[0]["weak"]  # the word is there, whatever the model thinks
    assert not search("pivots", one, e)[0]["weak"]  # "pivots" counts as "pivot"


def test_the_word_table_settles_borderline_matches():
    class Borderline(FakeEmbedder):
        def __init__(self, words):
            self.words = words

        def query(self, text):
            return np.array([.3, 0, 0], np.float32)

        def words_match(self, question, texts):
            return self.words
    one = [recording("a", [{"start": 0, "end": 10, "text": "row"}], FakeEmbedder())]
    assert search("sourdough bread", one, Borderline(.3))[0]["weak"]
    assert not search("sourdough bread", one, Borderline(.6))[0]["weak"]


class FakeReader:
    """Always sure the last text it is given is the answer."""

    def choose(self, question, texts):
        self.seen = texts
        return [0.0] * (len(texts) - 1) + [1.0]


def test_a_reader_can_change_the_order_but_not_past_a_clear_winner():
    texts = [f"the dog barks {'loudly ' * i}" for i in range(8)] + ["cats"]
    parts = [{"start": i * 10, "end": i * 10 + 9, "text": t} for i, t in enumerate(texts)]
    embedder, reader = FakeEmbedder(), FakeReader()
    close = [{"name": "a", "passages": parts, "vectors": np.tile(embedder.documents(["dog"]), (9, 1))}]
    plain = search("dog barks", close, embedder, top=6)
    read = search("dog barks", close, embedder, top=5, reader=reader)
    assert reader.seen == [r["text"] for r in plain]
    assert read[0]["text"] == plain[5]["text"] and len(read) == 5


class Unreachable:
    """fastembed when it can't download the model."""

    @staticmethod
    def list_supported_models():
        return []

    @staticmethod
    def add_custom_model(*args, **kwargs):
        pass

    def __init__(self, name):
        raise ValueError(f"Could not load model {name} from any source.")


def test_no_internet_for_the_search_model_is_one_plain_line(tmp_path, monkeypatch):
    import fastembed

    from lecture_search import cli
    monkeypatch.setattr(fastembed, "TextEmbedding", Unreachable)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/" + name)  # ffmpeg isn't what's tested
    with pytest.raises(SystemExit, match="needs an internet connection") as e:
        cli.main(["--library", str(tmp_path), "open", "--no-browser"])
    assert "from any source" in str(e.value)


def test_no_internet_for_the_word_table_is_one_plain_line(monkeypatch):
    import huggingface_hub

    from lecture_search.wordtable import WORDS, WordTable

    def snapshot_download(name, allow_patterns, local_files_only=False):
        raise FileNotFoundError("not here") if local_files_only else ConnectionError("proxy said no")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    with pytest.raises(SystemExit, match=f"{WORDS}.*internet connection.*\\nproxy said no"):
        WordTable()
