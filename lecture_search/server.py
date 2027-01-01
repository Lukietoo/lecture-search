"""A small local web server: the page, the video (with seeking) and search."""
import json
import mimetypes
import re
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import library, reader, webpage
from .search import search

PAGE = Path(__file__).with_name("index.html")


def byte_range(header, size):
    """Parse a Range header into (first, last), or None if there is nothing to honor."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header or "")
    if not match or match.groups() == ("", ""):
        return None
    first, last = match.groups()
    if first == "":
        return max(size - int(last), 0), size - 1
    if last and int(last) < int(first):
        return None  # not a valid range, so send the whole file, as RFC 9110 says
    return int(first), min(int(last), size - 1) if last else size - 1


def make_server(shelf, port=8000):
    class Handler(BaseHTTPRequestHandler):
        def allowed(self):
            """Only this page, on this computer. Other websites could otherwise reach the server through the browser."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host in ("127.0.0.1", "localhost"):
                return True
            self.send_error(403)
            return False

        def do_GET(self):
            if not self.allowed():
                return
            url = urlparse(self.path)
            parts = [unquote(p) for p in url.path.strip("/").split("/")]
            recording = shelf.find(parts[1]) if len(parts) > 1 else None
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/course":
                self.json(shelf.course())
            elif url.path == "/jobs":
                self.json(shelf.jobs)
            elif url.path == "/watch":
                self.json(shelf.watching())
            elif url.path == "/reader":
                self.json({"ready": bool(shelf.reader), "size": reader.SIZE, "memory": reader.MEMORY})
            elif url.path == "/quiz":
                asked = parse_qs(url.query)
                if not shelf.reader:
                    return self.send_error(409, "The language model isn't here yet")
                self.json(shelf.quiz(asked.get("course", [""])[0], asked.get("name", [""])[0]))
            elif url.path == "/search":
                asked = parse_qs(url.query)
                chosen = library.in_course(shelf.recordings, asked.get("course", [""])[0])
                hits = search(asked.get("q", [""])[0], chosen, shelf.embedder, reader=shelf.reader if "read" in asked else None)
                for h in hits:
                    h["lines"] = [s for s in shelf.lines[h["recording"]] if h["start"] <= s["start"] and s["end"] <= h["end"]]
                self.json(hits)
            elif parts[0] == "lines" and recording:
                self.json(shelf.lines[recording["name"]])
            elif parts[0] == "media" and recording:
                self.media(Path(recording["media"]))
            elif parts[0] == "files" and recording and re.fullmatch(r"sheet\.jpg|frames/\d+\.jpg", "/".join(parts[2:])):
                picture = recording["folder"] / "/".join(parts[2:])
                self.send(picture.read_bytes(), "image/jpeg") if picture.is_file() else self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            """Save an upload and queue it, move or remove a recording, get the model, check an answer, watch the downloads, or add from a web page. The header can't be sent by another website without asking first."""
            url = urlparse(self.path)
            self.close_connection = True
            if not self.allowed():
                return
            if url.path not in ("/upload", "/move", "/remove", "/reader", "/answer", "/links", "/fetch", "/watch") or not shelf.root or self.headers.get("X-Lecture-Search") != "1":
                return self.send_error(403)
            if url.path == "/reader":
                shelf.get_reader()
                return self.json({"ready": bool(shelf.reader), "size": reader.SIZE, "memory": reader.MEMORY})
            asked = parse_qs(url.query)
            name, course = asked.get("name", [""])[0], asked.get("course", [""])[0]
            if url.path == "/watch":
                shelf.watch(asked.get("on") == ["1"], course)
                return self.json(shelf.watching())
            if url.path in ("/links", "/fetch"):
                size = self.headers.get("Content-Length", "")
                body = self.rfile.read(min(int(size), 1_000_000) if size.isdigit() else 0).decode("utf-8", "replace")
                if url.path == "/links":
                    try:
                        return self.json(shelf.links(body))
                    except ValueError as e:
                        return self.json({"error": str(e)})
                wanted = [{"url": str(r["url"]), "title": str(r["title"])} for r in json.loads(body)]
                shelf.fetch([r for r in wanted if webpage.is_recording(r["url"])], course)
                return self.json({})
            if url.path == "/answer":
                key, size = asked.get("key", [""])[0], self.headers.get("Content-Length", "")
                recording = shelf.find(name)
                if not shelf.reader or not recording or not shelf.tutor(recording).saved.get(key, {}).get("question"):
                    return self.send_error(404)
                given = self.rfile.read(min(int(size), 20_000) if size.isdigit() else 0).decode("utf-8", "replace")
                return self.json(shelf.answer(name, key, given))
            if url.path in ("/move", "/remove"):
                if not shelf.find(name):
                    return self.send_error(404)
                shelf.move(name, course) if url.path == "/move" else shelf.remove(name)
                return self.json(shelf.course())
            left = self.headers.get("Content-Length", "")
            if not left.isdigit() or int(left) == 0:
                return self.send_error(400, "The file is empty")
            left = int(left)
            path, draft = shelf.place(name)
            try:
                if shutil.disk_usage(draft.parent).free < left * 1.1:
                    return self.send_error(507, "Not enough disk space")
                with draft.open("wb") as f:
                    while left and (chunk := self.rfile.read(min(1 << 20, left))):
                        f.write(chunk)
                        left -= len(chunk)
                if left:
                    return
                draft.replace(path)
                library.set_course(library.folder_for(shelf.root, path), course)
                self.json(shelf.start(path))
            finally:
                draft.unlink(missing_ok=True)

        def json(self, data):
            self.send(json.dumps(data).encode(), "application/json")

        def send(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def media(self, path):
            if not path.is_file():
                return self.send_error(404, "The recording was moved or deleted")
            size = path.stat().st_size
            wanted = byte_range(self.headers.get("Range"), size)
            first, last = wanted or (0, size - 1)
            if first >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206 if wanted else 200)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(last - first + 1))
            if wanted:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            try:
                with path.open("rb") as f:
                    f.seek(first)
                    left = last - first + 1
                    while left and (chunk := f.read(min(1 << 18, left))):
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser stops a request each time it seeks

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
