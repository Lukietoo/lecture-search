import functools
import http.server
import threading

import pytest
from test_shelf import serve, settle  # noqa: F401  (serve is a fixture)

from lecture_search import webpage

PAGE = """<html><head><title>CS 1</title></head><body>
<a href="week%201/Lecture%201.mp4">Lecture 1: <b>Dogs</b></a> <a href="week%201/Lecture%201.mp4"><img src="x.png"></a>
<a href="l2.mp3?token=5">Download (mp3, 20 MB)</a> <a href="notes.pdf">Notes</a> <a href="mailto:a@b.c">mail</a>
<a href="https://youtu.be/abc">Lecture 3</a> <iframe src="https://www.youtube.com/embed/def"></iframe>
<video><source src="/clip.webm"></video> <a href="login.mp4">Lecture 4</a></body></html>"""
FEED = """<?xml version="1.0"?><rss><channel><title>Show</title>
<item><title><![CDATA[Cats & more]]></title><enclosure url="http://example.com/1.mp3" type="audio/mpeg"/></item>
<item><title>Birds</title><enclosure url="http://example.com/2.mp3"></enclosure></item></channel></rss>"""


@pytest.fixture
def site(tmp_path):
    folder = tmp_path / "www"
    (folder / "week 1").mkdir(parents=True)
    (folder / "index.html").write_text(PAGE)
    (folder / "feed.xml").write_text(FEED)
    (folder / "week 1" / "Lecture 1.mp4").write_bytes(b"sound")
    (folder / "l2.mp3").write_bytes(b"bad")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/login.mp4":  # sends a sign-in page, as many course sites do
                self.path = "/index.html"
            if self.path == "/private":
                return self.send_error(401)
            super().do_GET()

        def log_message(self, *args):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_a_page_lists_its_recordings_once_with_useful_names(site):
    found, youtube = webpage.recordings(site + "/")
    assert [r["title"] for r in found] == ["Lecture 1: Dogs", "l2", "clip", "Lecture 4"]
    assert found[0]["url"] == site + "/week%201/Lecture%201.mp4" and youtube == 2


def test_a_podcast_feed_and_a_direct_link(site):
    assert [r["title"] for r in webpage.recordings(site + "/feed.xml")[0]] == ["Cats & more", "Birds"]
    assert webpage.recordings(site + "/l2.mp3")[0] == [{"url": site + "/l2.mp3", "title": "l2"}]


@pytest.mark.parametrize("url, message", [("/private", "needs a login"), ("/nope", "error 404")])
def test_problems_are_one_plain_line(site, url, message):
    with pytest.raises(ValueError, match=message):
        webpage.recordings(site + url)


def test_only_web_addresses(tmp_path):
    for url in ("file:///etc/passwd", "ftp://example.com/a.mp4"):
        with pytest.raises(ValueError, match="web address"):
            webpage.recordings(url)


def test_ticked_recordings_are_downloaded_into_the_course(site, serve, tmp_path):  # noqa: F811
    shelf, _ = serve()
    found = shelf.links(site)["recordings"]
    assert not any(r["have"] for r in found)
    shelf.fetch([found[0], found[1], found[3]], "Math 54")
    settle(shelf)
    assert [(r["name"], r["course"]) for r in shelf.recordings] == [("lecture-1-dogs", "Math 54")]
    assert "web page" in shelf.jobs[2]["error"]
    assert [r["have"] for r in shelf.links(site)["recordings"]] == [True, False, False, False]
    assert not (tmp_path / "lecture-4").exists()
