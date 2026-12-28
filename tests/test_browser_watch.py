"""Optional real-browser regression; install playwright and Chromium to run it.

Everything stays in a temporary local library, with fake transcription/embedding.
"""
import os
import subprocess
import threading
import time

import pytest
from test_search import FakeEmbedder
from test_shelf import fake_process, settle

from lecture_search import library, reader
from lecture_search.server import make_server
from lecture_search.shelf import Shelf


@pytest.mark.parametrize("watch_first", [True, False])
def test_rename_course_keeps_download_destination(tmp_path, monkeypatch, watch_first):
    playwright = pytest.importorskip("playwright.sync_api")
    monkeypatch.setattr(reader, "find", lambda: None)
    root, inbox = tmp_path / "library", tmp_path / "Downloads"
    root.mkdir()
    inbox.mkdir()
    media = tmp_path / "Lecture 1.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                    str(media)], check=True)
    embedder = FakeEmbedder()
    folder = fake_process(root, media, embedder, lambda *a: None)
    library.set_course(folder, "Math 54")
    shelf = Shelf(library.load(root), embedder, root, fake_process, inbox)
    shelf.downloads.every = .05
    server = make_server(shelf, port=0)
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
                page = browser.new_page()
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(address)
                page.locator("#which").select_option("Math 54")
                if watch_first:
                    if page.locator("#clear").is_visible():
                        page.locator("#clear").click()
                    page.get_by_role("button", name="Add recording").click()
                    page.get_by_role("button", name="Watch my downloads").click()
                    playwright.expect(page.locator("#work")).to_contain_text("added to Math 54")
                # Open the lecture from the local recording list, then rename its course.
                if not page.get_by_role("button", name="Rename").is_visible():
                    page.locator("#list button").first.click()
                page.get_by_role("button", name="Rename").wait_for()
                page.get_by_role("button", name="Rename").click()
                name = page.get_by_label("Name of the course")
                name.fill("Linear Algebra")
                name.press("Enter")
                playwright.expect(page.locator("#which")).to_have_value("Linear Algebra")
                if watch_first:
                    playwright.expect(page.locator("#work")).to_contain_text("added to Linear Algebra")
                else:
                    assert not shelf.watching()["on"]
                    page.locator("#clear").click()
                    page.get_by_role("button", name="Add recording").click()
                    page.get_by_role("button", name="Watch my downloads").click()
                    playwright.expect(page.locator("#work")).to_contain_text("added to Linear Algebra")
                # The next completed download goes to the new course, not an old resurrected course.
                (inbox / "Lecture 2.mp3").write_bytes(b"synthetic lecture")
                for _ in range(100):
                    if len(shelf.recordings) == 2:
                        break
                    time.sleep(.05)
                settle(shelf)
                assert [r["course"] for r in shelf.recordings] == ["Linear Algebra", "Linear Algebra"]
                assert not errors
    finally:
        shelf.downloads.stop()
        server.shutdown()
        server.server_close()
