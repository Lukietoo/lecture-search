"""A small local web server: the page, the video (with seeking) and search."""
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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


def make_server(recording, embedder, port=8000):
    lines = sentences(recording["words"])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/info":
                self.json({"title": recording["title"], "lines": lines})
            elif url.path == "/search":
                question = parse_qs(url.query).get("q", [""])[0]
                self.json(search(question, recording["passages"], recording["vectors"], embedder))
            elif url.path == "/media":
                self.media(Path(recording["media"]))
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
