import time

from test_search import FakeEmbedder
from test_shelf import fake_process, settle

from lecture_search import library
from lecture_search.downloads import Downloads
from lecture_search.shelf import Shelf


def watching(folder):
    """A watcher that has seen what is there, without its thread, so each check happens when the test says so."""
    found = []
    d = Downloads(folder, lambda path: found.append(path.name))
    d.known, d.growing = set(d.look()), {}
    return d, found


def test_only_finished_new_recordings_count(tmp_path):
    (tmp_path / "old.mp4").write_bytes(b"home video")
    d, found = watching(tmp_path)
    (tmp_path / "notes.pdf").write_bytes(b"x")
    (tmp_path / "chrome.mp4.crdownload").write_bytes(b"half")
    (tmp_path / "firefox.mp4").touch()
    (tmp_path / "firefox.mp4.part").write_bytes(b"half")
    (tmp_path / "copying.mp4").write_bytes(b"half")
    d.check()
    (tmp_path / "copying.mp4").write_bytes(b"half and more")
    d.check()
    assert found == []
    (tmp_path / "chrome.mp4.crdownload").rename(tmp_path / "chrome.mp4")
    (tmp_path / "firefox.mp4.part").replace(tmp_path / "firefox.mp4")
    (tmp_path / "old.mp4").rename(tmp_path / "older.mp4")
    for _ in range(4):
        d.check()
    assert sorted(found) == ["chrome.mp4", "copying.mp4", "firefox.mp4"]


def test_a_folder_that_cannot_be_read_says_so(tmp_path):
    d = Downloads(tmp_path / "nowhere", None)
    d.start()
    assert not d.on and "nowhere" in d.error
    d.stop()
    assert d.error == ""


def test_a_download_joins_the_course_once_and_the_file_stays(tmp_path):
    inbox, root = tmp_path / "Downloads", tmp_path / "library"
    inbox.mkdir()
    root.mkdir()
    shelf = Shelf([], FakeEmbedder(), root, fake_process, inbox)
    shelf.downloads.every = .02
    shelf.watch(True, "Math 54")
    assert shelf.watching() == {"on": True, "folder": "Downloads", "course": "Math 54", "error": ""}
    (inbox / "Lecture 12.mp4").write_bytes(b"lecture")
    for _ in range(200):
        if shelf.recordings:
            break
        time.sleep(.02)
    settle(shelf)
    (inbox / "Lecture 12 (1).mp4").write_bytes(b"lecture")
    time.sleep(.2)
    shelf.watch(False)
    (inbox / "Lecture 13.mp4").write_bytes(b"another")
    time.sleep(.2)
    assert [(r["title"], r["course"]) for r in shelf.recordings] == [("Lecture 12", "Math 54")]
    assert len(shelf.jobs) == 1 and (inbox / "Lecture 12.mp4").exists()
    (inbox / "Lecture 12.mp4").unlink()
    assert (root / "_recordings" / "Lecture 12.mp4").read_bytes() == b"lecture"
    assert library.course_of(shelf.recordings[0]["folder"]) == "Math 54"


def test_rewriting_a_download_does_not_change_the_library_copy(tmp_path):
    source = tmp_path / "Lecture 1.mp4"
    source.write_bytes(b"original")
    shelf = Shelf([], FakeEmbedder(), tmp_path / "library", fake_process)
    shelf.take(source)
    settle(shelf)
    source.write_bytes(b"replacement")
    assert (shelf.uploads / source.name).read_bytes() == b"original"
    shelf.take(source)
    settle(shelf)
    assert (shelf.uploads / "Lecture 1 2.mp4").read_bytes() == b"replacement"


def test_failed_copy_leaves_the_name_free_to_retry(tmp_path, monkeypatch):
    def interrupted(source, destination):
        destination.write_bytes(b"partial")
        raise OSError("disk full")

    source = tmp_path / "Lecture 1.mp4"
    source.write_bytes(b"original")
    shelf = Shelf([], FakeEmbedder(), tmp_path / "library", fake_process)
    with monkeypatch.context() as m:
        m.setattr("lecture_search.shelf.shutil.copyfile", interrupted)
        shelf.downloaded(source)
    assert shelf.jobs[0]["error"] == "disk full"
    assert not list(shelf.uploads.iterdir())
    shelf.take(source)
    settle(shelf)
    assert (shelf.uploads / source.name).read_bytes() == b"original"
