"""Use the page in real browser engines: drop a recording on it, wait, ask, and see the video play.

Usage: python tests/browser.py talk.mp4 "a question" [engine ...]     (engines: chromium, firefox, webkit)
Needs `pip install playwright` and `playwright install webkit firefox`. pytest does not run this file.
"""
import base64
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ADDRESS = "http://127.0.0.1:8765"
DROP = """([name, data]) => {
  const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0)), carried = new DataTransfer();
  carried.items.add(new File([bytes], name, { type: "video/mp4" }));
  for (const kind of ["dragenter", "dragover", "drop"])
    document.querySelector("main").dispatchEvent(new DragEvent(kind, { dataTransfer: carried, bubbles: true, cancelable: true }));
}"""


def wait_for_server():
    for _ in range(120):
        try:
            return urllib.request.urlopen(ADDRESS + "/course")
        except OSError:
            time.sleep(.5)
    raise SystemExit("The server did not start")


def add(page, talk):
    expect(page.get_by_text("Drop a lecture, meeting or podcast here.")).to_be_visible()
    page.evaluate(DROP, [talk.name, base64.b64encode(talk.read_bytes()).decode()])
    expect(page.locator("#work div")).to_have_count(1)
    expect(page.get_by_placeholder(f"Ask about {talk.stem}")).to_be_visible(timeout=240_000)
    expect(page.locator("#work div")).to_have_count(0)


def ask(page, question):
    page.locator("input[name=q]").fill(question)
    page.keyboard.press("Enter")
    expect(page.locator(".hit").first).to_be_visible()
    page.wait_for_function("document.querySelector('video').currentTime > hits[0].start + .5", timeout=20_000)
    expect(page.locator(".hit.on")).to_have_count(1)
    assert page.evaluate("document.body.scrollWidth <= innerWidth"), "the page is wider than the screen"
    page.locator(".hit").last.click()
    page.wait_for_function("hits.on === hits.length - 1 && Math.abs(document.querySelector('video').currentTime - hits.at(-1).start) < 5")
    page.reload()
    expect(page.locator(".hit").first).to_be_visible()
    expect(page.locator("input[name=q]")).to_have_value(question)
    page.locator("#clear").click()
    expect(page.locator("body")).not_to_have_class(re.compile("found"))
    page.go_back()
    expect(page.locator(".hit").first).to_be_visible()
    page.go_back()
    expect(page.locator("body")).not_to_have_class(re.compile("found"))


def courses(page, name):
    """Make a course, put the recording in it, search it, and see that an empty one finds nothing."""
    page.locator("canvas").click()
    page.get_by_label("Course for").select_option("New course\u2026")
    page.get_by_label("Name of the new course").last.fill(name)
    page.keyboard.press("Enter")
    expect(page.get_by_label("Course for")).to_have_value(name)
    page.locator("#which").select_option(name)
    page.locator("input[name=q]").fill("garden")
    page.keyboard.press("Enter")
    expect(page.locator(".hit").first).to_be_visible()
    page.locator("#which").select_option("New course\u2026")
    page.locator("#fresh").fill("Empty")
    page.keyboard.press("Enter")
    expect(page.get_by_text("Drop the recordings for Empty here.")).to_be_visible()
    page.locator("#which").select_option("")
    expect(page.locator("canvas")).to_be_visible()


def main(talk, question, engines):
    talk = Path(talk)
    with tempfile.TemporaryDirectory() as library, sync_playwright() as p:
        server = subprocess.Popen(["lecture-search", "--library", library, "open", "--port", "8765", "--no-browser"])
        try:
            wait_for_server()
            for n, engine in enumerate(engines):
                browser = getattr(p, engine).launch()
                sizes = {"desktop": {"viewport": {"width": 1200, "height": 750}}}
                if engine != "firefox":  # Firefox has no phone mode here
                    sizes["phone"] = p.devices["iPhone 13"] if engine == "webkit" else p.devices["Pixel 7"]
                for size, options in sizes.items():
                    page, errors = browser.new_context(**options).new_page(), []
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(ADDRESS)
                    if n == 0 and size == "desktop":
                        add(page, talk)
                    ask(page, question)
                    page.screenshot(path=f"{engine}-{size}.png")
                    courses(page, f"{engine} {size}")
                    assert not errors, errors
                    print(f"{engine} {size}: ok", flush=True)
                browser.close()
        finally:
            server.terminate()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["webkit", "firefox"])
