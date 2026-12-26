import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from test_search import FakeEmbedder, words

from lecture_search import library
from lecture_search.cli import default_library
from lecture_search.cli import serve as serve_on
from lecture_search.server import make_server
from lecture_search.shelf import Shelf


def fake_process(root, media, embedder, report):
    """Stands in for speech to text. A file that says "bad" can't be read."""
    if b"offline" in media.read_bytes():
        raise OSError("No connection.")
    if b"bad" in media.read_bytes():
        raise SystemExit("Could not read audio")
    report("Transcribing", 1, 2)
    folder = library.add(root, media, words("The dog barks. " * 40))
    library.index(folder, embedder)
    return folder


@pytest.fixture
def serve(tmp_path):
    servers = []

    def start():
        have = library.load(tmp_path) if library.names(tmp_path) else []
        shelf = Shelf(have, FakeEmbedder(), tmp_path, fake_process)
        server = make_server(shelf, port=0)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return shelf, f"http://127.0.0.1:{server.server_address[1]}"
    yield start
    for s in servers:
        s.shutdown()


def post(base, name, body, **headers):
    r = urllib.request.Request(f"{base}/upload?name={name}", data=body, headers={"X-Lecture-Search": "1", **headers})
    return json.load(urllib.request.urlopen(r))


def settle(shelf):
    for _ in range(200):
        if all(j["done"] or j["error"] for j in shelf.jobs):
            return
        time.sleep(.02)
    raise AssertionError(shelf.jobs)


def test_an_upload_becomes_searchable(serve, tmp_path):
    shelf, base = serve()
    assert json.load(urllib.request.urlopen(base + "/course")) == []
    post(base, "My%20Talk.mp3", b"sound")
    settle(shelf)
    assert [r["name"] for r in json.load(urllib.request.urlopen(base + "/course"))] == ["my-talk"]
    assert json.load(urllib.request.urlopen(base + "/search?q=dog"))[0]["recording"] == "my-talk"
    assert urllib.request.urlopen(base + "/media/my-talk").read() == b"sound"


def test_the_same_name_twice_keeps_both(serve):
    shelf, base = serve()
    for body in (b"one", b"two"):
        post(base, "talk.mp3", body)
    settle(shelf)
    assert [r["name"] for r in shelf.recordings] == ["talk", "talk-2"]


def test_a_bad_file_is_reported_and_removed(serve, tmp_path):
    shelf, base = serve()
    post(base, "x.mp3", b"bad")
    settle(shelf)
    assert shelf.jobs[0]["error"] == "No sound could be read from this file"
    assert list((tmp_path / "_recordings").iterdir()) == [] and shelf.recordings == []


def test_a_good_file_is_kept_when_something_else_fails(serve, tmp_path):
    shelf, base = serve()
    post(base, "x.mp3", b"offline")
    settle(shelf)
    assert shelf.jobs[0]["error"].startswith("No connection. It will try again")
    assert [p.name for p in (tmp_path / "_recordings").iterdir()] == ["x.mp3"]


def test_a_busy_port_moves_to_the_next(tmp_path):
    first, port = serve_on(Shelf([], FakeEmbedder()), 8790)
    second, other = serve_on(Shelf([], FakeEmbedder()), port)
    first.server_close(), second.server_close()
    assert other > port


def test_the_library_does_not_depend_on_where_you_run_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert default_library() == Path.home() / "lecture-search"
    talk = tmp_path / "talk.mp3"
    talk.write_bytes(b"sound")
    fake_process(tmp_path / "library", talk, FakeEmbedder(), lambda *a: None)
    assert default_library() == Path("library")


def test_names_cannot_leave_the_library(serve, tmp_path):
    shelf, base = serve()
    for name in ("..%2F..%2Fevil.mp3", "%2Fetc%2Fevil.mp3", "..%5Cevil.mp3", ""):
        post(base, name, b"sound")
    settle(shelf)
    assert not any(j["error"] for j in shelf.jobs)
    assert all(p.parent == tmp_path / "_recordings" for p in tmp_path.parent.rglob("evil*.mp3"))


def test_unfinished_uploads_continue_after_a_restart(serve, tmp_path):
    (tmp_path / "_recordings").mkdir()
    (tmp_path / "_recordings/left.mp3").write_bytes(b"sound")
    (tmp_path / "_recordings/cut.mp3.part").write_bytes(b"so")
    shelf, _ = serve()
    settle(shelf)
    assert [r["name"] for r in shelf.recordings] == ["left"]
    assert not (tmp_path / "_recordings/cut.mp3.part").exists()
    again, _ = serve()
    assert again.jobs == [] and len(again.recordings) == 1


def ask_to_remove(base, name, header="1"):
    r = urllib.request.Request(f"{base}/remove?name={name}", data=b"", headers={"X-Lecture-Search": header})
    return json.load(urllib.request.urlopen(r))


def test_removing_a_dropped_recording_deletes_our_copy(serve, tmp_path):
    shelf, base = serve()
    for name in ("one.mp3", "two.mp3"):
        post(base, name, b"sound")
    settle(shelf)
    assert [r["name"] for r in ask_to_remove(base, "one")] == ["two"]
    assert [p.name for p in (tmp_path / "_recordings").iterdir()] == ["two.mp3"] and not (tmp_path / "one").exists()
    assert {h["recording"] for h in json.load(urllib.request.urlopen(base + "/search?q=dog"))} == {"two"}


def test_removing_leaves_the_original_file(serve, tmp_path):
    original = tmp_path.parent / "original.mp3"
    original.write_bytes(b"sound")
    fake_process(tmp_path, original, FakeEmbedder(), lambda *a: None)
    _, base = serve()
    assert ask_to_remove(base, "original") == []
    assert original.exists() and not (tmp_path / "original").exists()


def test_removing_needs_the_page_and_a_real_name(serve, tmp_path):
    shelf, base = serve()
    post(base, "one.mp3", b"sound")
    settle(shelf)
    for name, header, code in (("one", "", 403), ("..", "1", 404), ("two", "1", 404)):
        with pytest.raises(urllib.error.HTTPError) as e:
            ask_to_remove(base, name, header)
        assert e.value.code == code
    assert len(shelf.recordings) == 1


@pytest.mark.parametrize("headers", [{"X-Lecture-Search": ""}, {"Host": "evil.example"}])
def test_other_websites_cannot_upload(serve, headers):
    _, base = serve()
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base, "x.mp3", b"sound", **headers)
    assert e.value.code == 403


def send(base, path):
    return json.load(urllib.request.urlopen(urllib.request.Request(base + path, data=b"", headers={"X-Lecture-Search": "1"})))


def test_a_course_keeps_its_recordings_and_searches_only_them(serve, tmp_path):
    shelf, base = serve()
    post(base, "one.mp3&course=Math%2054", b"sound")
    post(base, "two.mp3", b"sound")
    settle(shelf)
    in_course = json.load(urllib.request.urlopen(base + "/search?q=dog&course=Math%2054"))
    assert {h["recording"] for h in in_course} == {"one"}
    assert {h["recording"] for h in json.load(urllib.request.urlopen(base + "/search?q=dog"))} == {"one", "two"}
    assert json.load(urllib.request.urlopen(base + "/search?q=dog&course=Chem")) == []
    moved = send(base, "/move?name=two&course=%20Math%20%20%0A54%20")
    assert [r["course"] for r in moved] == ["Math 54", "Math 54"]
    send(base, "/move?name=one&course=")
    assert [r["course"] for r in library.load(tmp_path)] == ["", "Math 54"]


def test_an_unfinished_upload_stays_in_its_course(serve, tmp_path):
    shelf, base = serve()
    post(base, "talk.mp3&course=Math%2054", b"offline")
    settle(shelf)
    (tmp_path / "_recordings" / "talk.mp3").write_bytes(b"sound")
    again, _ = serve()
    settle(again)
    assert [r["course"] for r in again.recordings] == ["Math 54"]


def test_the_quiz_asks_and_checks_over_the_web(serve, tmp_path):
    from test_tutor import FakeReader
    shelf, base = serve()
    shelf.reader = None
    post(base, "talk.mp3&course=Dogs", b"sound")
    settle(shelf)
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(base + "/quiz")
    assert e.value.code == 409
    shelf.reader = FakeReader()
    asked = json.load(urllib.request.urlopen(base + "/quiz?course=Dogs"))
    path = f"{base}/answer?name={asked['recording']}&key={asked['key']}"
    answer = urllib.request.Request(path, data="a dog".encode(), headers={"X-Lecture-Search": "1"})
    assert json.load(urllib.request.urlopen(answer))["verdict"] == "right"
    assert json.load(urllib.request.urlopen(base + "/quiz?course=Dogs"))["question"] is None
    assert json.load(urllib.request.urlopen(base + "/quiz?course=Cats"))["question"] is None
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(urllib.request.Request(f"{base}/answer?name=talk&key=999", data=b"x", headers={"X-Lecture-Search": "1"}))
    assert e.value.code == 404
