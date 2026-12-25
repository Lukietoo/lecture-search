import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from lecture_search import library
from lecture_search.server import make_server
from lecture_search.shelf import Shelf
from tests.test_search import FakeEmbedder, words


def fake_process(root, media, embedder, report):
    """Stands in for speech to text. A file that says "bad" can't be read."""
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


@pytest.mark.parametrize("headers", [{"X-Lecture-Search": ""}, {"Host": "evil.example"}])
def test_other_websites_cannot_upload(serve, headers):
    _, base = serve()
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base, "x.mp3", b"sound", **headers)
    assert e.value.code == 403
