"""Finds the recordings a course website or podcast feed links to, and downloads them."""
import re
import shutil
import urllib.error
import urllib.request
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

KINDS = (".mp4", ".m4v", ".mov", ".webm", ".mkv", ".mp3", ".m4a", ".aac", ".wav", ".ogg", ".opus")
AGENT = {"User-Agent": "lecture-search"}
VAGUE = set("download watch play listen view open video audio recording link here this the file mp4 mp3 m4a webm hd sd mb gb".split())


def vague(name):
    """Whether a link's text says nothing about which recording it is, like "Download (mp4, 200 MB)"."""
    return all(w in VAGUE or re.fullmatch(r"\d+p?", w) for w in re.findall(r"\w+", name.lower()))


def open_url(url):
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError("That isn't a web address")
    try:
        return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=30)
    except urllib.error.HTTPError as e:
        raise ValueError("That page needs a login" if e.code in (401, 403) else f"The website answered with error {e.code}") from None
    except (OSError, ValueError) as e:
        raise ValueError(f"The website didn't answer ({getattr(e, 'reason', e)})") from None


class Links(HTMLParser):
    """Every address on the page with the text that names it. Also reads RSS, which puts the name in <title>."""

    def __init__(self, base):
        super().__init__()
        self.base, self.found, self.link, self.item, self.title = base, [], None, None, False

    def handle_starttag(self, tag, attributes):
        a = dict(attributes)
        if tag == "base" and a.get("href"):
            self.base = urljoin(self.base, a["href"])
        elif tag == "item":
            self.item = [""]
        elif tag == "title" and self.item:
            self.title = True
        elif tag == "a" and a.get("href"):
            self.link = [a["href"], [], a.get("title") or a.get("aria-label") or ""]
        elif tag in ("video", "audio", "source", "iframe") and a.get("src"):
            self.add(a["src"], a.get("title") or "")
        elif tag == "enclosure" and a.get("url"):
            self.add(a["url"], self.item[0] if self.item else "")

    handle_startendtag = handle_starttag

    def handle_data(self, data):
        if self.link:
            self.link[1].append(data)
        elif self.title:
            self.item[0] += data

    def handle_endtag(self, tag):
        if tag == "a" and self.link:
            href, text, label = self.link
            self.link = None
            self.add(href, "".join(text) or label)
        elif tag == "title":
            self.title = False
        elif tag == "item":
            self.item = None

    def add(self, address, name):
        try:
            self.found.append((urljoin(self.base, address.strip()), " ".join(name.split())))
        except ValueError:
            pass  # not an address


def recordings(url):
    """The page's recordings as [{url, title}], in page order, and how many of its links go to YouTube."""
    url = url.strip() if "://" in url else "https://" + url.strip()
    with open_url(url) as answer:
        here, kind = answer.geturl(), answer.headers.get_content_type()
        if is_recording(here) or kind.startswith(("video/", "audio/")):
            return [{"url": here, "title": stem(here)}], 0
        page = Links(here)
        text = answer.read(5_000_000).decode(answer.headers.get_content_charset() or "utf-8", "replace")
        page.feed(re.sub(r"<!\[CDATA\[(.*?)\]\]>", lambda m: escape(m[1]), text, flags=re.S))  # feeds wrap names in these
    named, youtube = {}, set()
    for address, name in page.found:
        if re.search(r"(^|\.)(youtube(-nocookie)?\.com|youtu\.be)$", urlparse(address).hostname or ""):
            youtube.add(address)
        elif is_recording(address) and (address not in named or not named[address]):
            named[address] = "" if vague(name) else name[:120]
    return [{"url": a, "title": n or stem(a)} for a, n in named.items()], len(youtube)


def is_recording(url):
    return urlparse(url).scheme in ("http", "https") and Path(urlparse(url).path).suffix.lower() in KINDS


def stem(url):
    return Path(unquote(urlparse(url).path)).stem or "recording"


def suffix(url):
    found = Path(urlparse(url).path).suffix.lower()
    return found if found in KINDS else ".mp4"


def download(url, path, report=lambda at, total: None):
    """Save to `path`. Raises ValueError with one plain line if it can't."""
    with open_url(url) as answer:
        if answer.headers.get_content_type() == "text/html":
            raise ValueError("The link opened a web page, not a recording. It may need a login")
        total, at = int(answer.headers.get("Content-Length") or 0), 0
        if shutil.disk_usage(path.parent).free < total * 1.1:
            raise ValueError("Not enough disk space")
        with path.open("wb") as f:
            while chunk := answer.read(1 << 18):
                f.write(chunk)
                at += len(chunk)
                report(at, max(total, at))
    if total and at < total:
        raise ValueError("The download was cut off")
