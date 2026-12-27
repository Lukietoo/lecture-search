import json
import shutil
import subprocess

import numpy as np
import pytest

from lecture_search import export as module
from lecture_search.export import export
from lecture_search.search import bm25
from lecture_search.wordtable import WordTable, tensor

VOCABULARY = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "row", "column", "piv", "##ot", "##s", "the", "what", "is", "a", "?", "'", "cafe", "dog"]


@pytest.fixture
def words(tmp_path):
    """A tiny word table in the same file formats as the real one."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    t = Tokenizer(models.WordPiece({w: i for i, w in enumerate(VOCABULARY)}, unk_token="[UNK]"))
    t.normalizer = normalizers.BertNormalizer()
    t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    folder = tmp_path / "model"
    folder.mkdir()
    t.save(str(folder / "tokenizer.json"))
    vectors = np.random.default_rng(1).normal(size=(len(VOCABULARY), 8)).astype(np.float32)
    header = json.dumps({"embeddings": {"dtype": "F32", "shape": list(vectors.shape), "data_offsets": [0, vectors.nbytes]}}).encode()
    (folder / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + vectors.tobytes())
    assert np.array_equal(tensor(folder / "model.safetensors", "embeddings"), vectors)
    return WordTable(folder)


@pytest.fixture
def recordings(tmp_path):
    media = tmp_path / "a.mp3"
    media.write_bytes(b"sound")
    texts = ["the row row", "what is a pivot", "columns", "dog"]
    return [{"name": "a", "folder": tmp_path, "title": "A", "course": "", "media": str(media), "duration": 40, "times": [], "tile": None,
             "columns": 1, "words": [[i, i + .5, f" w{i}."] for i in range(4)],
             "passages": [{"start": i * 10, "end": i * 10 + 9, "text": t} for i, t in enumerate(texts)]}]


def test_export_writes_a_whole_site(tmp_path, words, recordings):
    out = export(recordings, tmp_path / "site", words)
    assert '<script src="site.js"><\\/script>' in (out / "index.html").read_text()
    assert (out / "files/a/media.mp3").read_bytes() == b"sound"
    assert (out / "words.bin").stat().st_size == words.table.size


def test_youtube_is_for_all_or_none(tmp_path, words, recordings):
    out = export(recordings, tmp_path / "site", words, {"a": "abc"})
    assert json.loads((out / "course.json").read_text())["course"][0]["youtube"] == "abc"
    assert not list((out / "files/a").glob("media*"))
    with pytest.raises(SystemExit):
        export(recordings, tmp_path / "site", words, {"b": "abc"})


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("question", ["what is a pivot?", "rows", "Café dogs' column", "zebra", "the"])
def test_the_browser_scores_like_python(tmp_path, words, recordings, question):
    out = export(recordings, tmp_path / "site", words)
    run = """
      const fs = require("fs"), site = require(process.argv[1] + "/site.js"), read = f => fs.readFileSync(process.argv[1] + "/" + f);
      const bytes = f => { const b = read(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
      site.prepare(JSON.parse(read("course.json")), bytes("passages.bin")); site.table = bytes("words.bin");
      console.log(JSON.stringify([site.pieces(process.argv[2]), site.search(process.argv[2], 9)]));"""
    pieces, hits = json.loads(subprocess.run(["node", "-e", run, str(out), question], capture_output=True, check=True, text=True).stdout)
    assert pieces == [i for i in words.tokenizer.encode(question, add_special_tokens=False).ids if i != words.unknown]
    texts = [p["text"] for p in recordings[0]["passages"]]
    key = bm25(question, texts)
    near = np.round(words.documents(texts) * 127) / 127 @ words.documents([question])[0]
    want = near + (module.KEYWORD_WEIGHT * key / key.max() if key.max() else 0)
    if question == "the":
        assert hits == []
    else:
        assert [h["score"] for h in hits] == pytest.approx(sorted(want, reverse=True), abs=1e-5)


def test_a_smaller_table_keeps_the_start_of_each_vector(words, tmp_path):
    small = WordTable(tmp_path / "model", size=4)
    vectors = tensor(tmp_path / "model/model.safetensors", "embeddings")[:, :4]
    assert np.allclose(small.table * small.scale, vectors, atol=small.scale)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_browser_searches_one_course(tmp_path, words, recordings):
    other = {**recordings[0], "name": "b", "course": "Math 54"}
    out = export([recordings[0], other], tmp_path / "site", words)
    run = """
      const fs = require("fs"), site = require(process.argv[1] + "/site.js"), read = f => fs.readFileSync(process.argv[1] + "/" + f);
      const bytes = f => { const b = read(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
      site.prepare(JSON.parse(read("course.json")), bytes("passages.bin")); site.table = bytes("words.bin");
      console.log(JSON.stringify([site.search("pivot", 9, "Math 54"), site.search("pivot", 9, "Chem")]));"""
    inside, nothing = json.loads(subprocess.run(["node", "-e", run, str(out)], capture_output=True, check=True, text=True).stdout)
    assert [h["recording"] for h in inside] == ["b"] * 4 and nothing == []
    assert inside[0]["text"] == "what is a pivot"


def test_an_example_can_belong_to_a_course(tmp_path, words, recordings):
    other = {**recordings[0], "name": "b", "course": "Math 54"}
    out = export([recordings[0], other], tmp_path / "site", words, examples=["Math 54=what is a pivot", "why is x = 2", "=what"])
    assert json.loads((out / "course.json").read_text())["examples"] == [["Math 54", "what is a pivot"], ["", "why is x = 2"], ["", "=what"]]


def test_the_quiz_is_only_exported_when_asked_and_without_anyones_answers(tmp_path, words, recordings):
    saved = {"0": {"question": "Why?", "answer": "Because.", "streak": 2, "tries": 5, "due": 123}}
    (tmp_path / "quiz.json").write_text(json.dumps(saved))
    read = lambda out: json.loads((out / "course.json").read_text())["course"][0]
    assert "quiz" not in read(export(recordings, tmp_path / "plain", words))
    assert read(export(recordings, tmp_path / "site", words, quiz=True))["quiz"] == [[0, 3.5, "Why?", "Because."]]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_web_quiz_asks_everything_once_then_what_was_missed(tmp_path, words, recordings):
    out = export(recordings, tmp_path / "site", words)
    run = """
      const fs = require("fs"), site = require(process.argv[1] + "/site.js"), data = JSON.parse(fs.readFileSync(process.argv[1] + "/course.json"));
      data.course[0].quiz = [[0, 1, "one?", "1"], [5, 6, "two?", "2"]]; site.prepare(data, new ArrayBuffer(0));
      const store = {}; globalThis.localStorage = { getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = v; }, removeItem: k => { delete store[k]; } };
      (async () => {
        const seen = [];
        for (const knew of [false, true, true]) { const q = await site.quiz("", ""); seen.push(q.question); site.mark(q.key, knew); }
        const end = await site.quiz("", ""); site.forget();
        console.log(JSON.stringify([seen, end, (await site.quiz("", "")).progress]));
      })();"""
    seen, end, fresh = json.loads(subprocess.run(["node", "-e", run, str(out)], capture_output=True, check=True, text=True).stdout)
    assert seen == ["one?", "two?", "one?"] and end == {}
    assert fresh == {"parts": 2, "known": 0, "missed": 0}


def test_the_trained_table_fits_the_small_model(words, tmp_path):
    from lecture_search.wordtable import QuestionTable
    table = QuestionTable(tmp_path / "model")
    assert table.table.dtype == np.int8 and table.table.shape[1] == table.turn.shape[1] == 128
    vectors = np.random.default_rng(2).normal(size=(5, 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    table.model = type("Fake", (), {"embed": lambda self, texts: iter(vectors[:len(texts)])})()
    squeezed = table.passages({"passages": [{"text": "x"}] * 5, "vectors": np.zeros((5, 768))})
    assert squeezed.shape == (5, 128) and np.linalg.norm(squeezed, axis=1).max() <= 1.001  # so it fits in 8 bits
