"""Exercise local multi-file uploads with a real browser and temporary library.

Only the expensive speech and embedding model calls are substituted.
"""
import os
import subprocess
import threading
from urllib.parse import parse_qs, urlsplit

import pytest
from test_search import FakeEmbedder
from test_shelf import fake_process, settle

from lecture_search import library, reader
from lecture_search.server import make_server
from lecture_search.shelf import Shelf


@pytest.mark.parametrize("viewport", [{"width": 1200, "height": 800}, {"width": 390, "height": 844}])
def test_switching_course_during_upload_keeps_batch_destination(tmp_path, monkeypatch, viewport):
    playwright = pytest.importorskip("playwright.sync_api")
    monkeypatch.setattr(reader, "find", lambda: None)
    root, media = tmp_path / "library", tmp_path / "media"
    root.mkdir()
    media.mkdir()
    for name, freq in [("Existing Math", 220), ("Existing CS", 330), ("Math lecture 1", 440), ("Math lecture 2", 550), ("CS lecture 1", 660)]:
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=1",
                        str(media / (name + ".mp3"))], check=True)
    embedder = FakeEmbedder()
    for name, course_name in [("Existing Math", "Math 54"), ("Existing CS", "CS 61B")]:
        folder = fake_process(root, media / (name + ".mp3"), embedder, lambda *a: None)
        library.set_course(folder, course_name)
    shelf = Shelf(library.load(root), embedder, root, fake_process)
    server = make_server(shelf, port=0)
    first_sent, release = threading.Event(), threading.Event()
    class SlowFirstUpload(server.RequestHandlerClass):
        def json(self, data):
            if urlsplit(self.path).path == "/upload" and not first_sent.is_set():
                first_sent.set()
                release.wait(20)
            super().json(data)
    server.RequestHandlerClass = SlowFirstUpload
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with playwright.sync_playwright() as p:
            try:
                browser = p.chromium.launch(executable_path=os.environ.get("LECTURE_TEST_CHROMIUM"))
            except playwright.Error as error:
                if "Executable doesn't exist" in str(error):
                    pytest.skip("Chromium is not installed; run playwright install chromium")
                raise
            with browser:
                page = browser.new_page(viewport=viewport)
                page.set_default_timeout(10000)
                errors, requests = [], []
                page.on("pageerror", lambda error: errors.append(str(error)))

                def record_upload(request):
                    url = urlsplit(request.url)
                    if url.path == "/upload":
                        query = parse_qs(url.query)
                        requests.append((query["name"][0], query.get("course", [""])[0]))

                page.on("request", record_upload)
                page.goto(address)
                course = page.get_by_label("Course", exact=True)
                course.select_option("Math 54")
                page.get_by_role("button", name="Add recording").click()
                with page.expect_file_chooser() as chooser:
                    page.get_by_role("button", name="From this computer").click()
                chooser.value.set_files([media / "Math lecture 1.mp3", media / "Math lecture 2.mp3"])
                for _ in range(200):
                    if first_sent.is_set():
                        break
                    page.wait_for_timeout(50)
                assert first_sent.is_set()
                course.select_option("CS 61B")
                release.set()
                for _ in range(200):
                    if len(shelf.recordings) == 4:
                        break
                    page.wait_for_timeout(50)
                settle(shelf)
                assert len(shelf.recordings) == 4
                actual = {r["title"]: r["course"] for r in shelf.recordings if r["title"].startswith("Math lecture")}
                print(f"{viewport}: requests={requests}, course assignments={actual}")
                assert actual == {"Math lecture 1": "Math 54", "Math lecture 2": "Math 54"}
                assert requests == [("Math lecture 1.mp3", "Math 54"), ("Math lecture 2.mp3", "Math 54")]
                playwright.expect(course).to_have_value("CS 61B")
                # A new file selection is a new batch and uses the new course.
                page.get_by_role("button", name="Add recording").click()
                with page.expect_file_chooser() as chooser:
                    page.get_by_role("button", name="From this computer").click()
                chooser.value.set_files(media / "CS lecture 1.mp3")
                for _ in range(200):
                    if len(shelf.recordings) == 5:
                        break
                    page.wait_for_timeout(50)
                settle(shelf)
                assert shelf.find("cs-lecture-1")["course"] == "CS 61B"
                assert requests[-1] == ("CS lecture 1.mp3", "CS 61B")
                course.select_option("Math 54")
                playwright.expect(page.locator("#list")).to_contain_text("Math lecture 1")
                playwright.expect(page.locator("#list")).to_contain_text("Math lecture 2")
                playwright.expect(page.locator("#list")).not_to_contain_text("CS lecture 1")
                assert not errors
    finally:
        release.set()
        shelf.downloads.stop()
        server.shutdown()
        server.server_close()
