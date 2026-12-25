"""A small local web server: the page, the video (with seeking) and search."""
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .passages import sentences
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
    return int(first), min(int(last), size - 1) if last else size - 1


def make_server(recordings, embedder, port=8000):
    by_name = {r["name"]: r for r in recordings}
    lines = {r["name"]: sentences(r["words"]) for r in recordings}
    course = [{k: r[k] for k in ("name", "title", "duration", "times", "tile", "columns")} for r in recordings]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            parts = [unquote(p) for p in url.path.strip("/").split("/")]
            recording = by_name.get(parts[1]) if len(parts) > 1 else None
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/course":
                self.json(course)
            elif url.path == "/search":
                question = parse_qs(url.query).get("q", [""])[0]
                hits = search(question, recordings, embedder)
                for h in hits:
                    h["lines"] = [s for s in lines[h["recording"]] if h["start"] <= s["start"] and s["end"] <= h["end"]]
                self.json(hits)
            elif parts[0] == "lines" and recording:
                self.json(lines[recording["name"]])
            elif parts[0] == "media" and recording:
                self.media(Path(recording["media"]))
            elif parts[0] == "files" and recording and re.fullmatch(r"sheet\.jpg|frames/\d+\.jpg", "/".join(parts[2:])):
                picture = recording["folder"] / "/".join(parts[2:])
                self.send(picture.read_bytes(), "image/jpeg") if picture.is_file() else self.send_error(404)
            else:
                self.send_error(404)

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
