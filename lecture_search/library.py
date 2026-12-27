"""One folder per recording: transcript.json, passages.json, vectors.npy, and course.txt if it is in a course."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .frames import attach, notes
from .passages import passages, sentences


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "recording"


def folder_for(root, media):
    return Path(root) / slug(Path(media).stem)


def length(media):
    """Seconds, or 0 if ffprobe cannot tell."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(media)],
                         capture_output=True, text=True).stdout.strip()
    return float(out) if out.replace(".", "", 1).isdigit() else 0


def add(root, media, words):
    """Save the transcript. Run `index` next to make it searchable."""
    media = Path(media).resolve()
    folder = folder_for(root, media)
    if not words:
        raise SystemExit(f"No speech found in {media.name}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "transcript.json").write_text(json.dumps(
        {"title": media.stem, "media": str(media), "duration": length(media), "words": words}))
    return folder


def course_of(folder):
    path = Path(folder) / "course.txt"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def set_course(folder, course):
    """Put a recording in a course, or in none with ""."""
    course = " ".join(course.split())[:80]
    path = Path(folder) / "course.txt"
    if course:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(course, encoding="utf-8")
    else:
        path.unlink(missing_ok=True)
    return course


def in_course(recordings, course):
    """The recordings of one course, or all of them with ""."""
    return [r for r in recordings if r["course"] == course] if course else list(recordings)


def index(folder, embedder):
    """Build the searchable files from the transcript, and from what was written, if it was read."""
    parts = passages(sentences(json.loads((folder / "transcript.json").read_text())["words"]))
    pictures = folder / "frames.json"
    if pictures.exists():
        attach(parts, notes(json.loads(pictures.read_text())["readings"]))
    (folder / "passages.json").write_text(json.dumps(parts))
    np.save(folder / "vectors.npy", embedder.documents([p["text"] for p in parts]))


def refresh(root, size, get_embedder, report=print):
    """Rebuild search for recordings that were added with an older search model."""
    embedder = None
    for name in names(root):
        if np.load(Path(root) / name / "vectors.npy", mmap_mode="r").shape[1] != size:
            embedder = embedder or get_embedder()
            report(f"Updating search for {name}")
            index(Path(root) / name, embedder)


def names(root):
    return sorted((p.parent.name for p in Path(root).glob("*/vectors.npy")), key=natural)


def natural(name):
    """Sort lecture 2 before lecture 14."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def load(root, name=None):
    """Load every recording, or only the named one."""
    found = names(root)
    if name and name not in found:
        raise SystemExit(f"No recording called {name}. Found: {', '.join(found) or 'none'}")
    if not found:
        raise SystemExit("Nothing to search yet. Start with: lecture-search add VIDEO")
    return [load_one(Path(root) / n) for n in ([name] if name else found)]


def load_one(folder):
    info = json.loads((folder / "transcript.json").read_text())
    pictures = folder / "frames.json"
    frames = json.loads(pictures.read_text()) if pictures.exists() else {"times": [], "tile": None, "columns": 1}
    parts = json.loads((folder / "passages.json").read_text())
    duration = max([info.get("duration") or 0, parts[-1]["end"], *frames["times"][-1:]])
    return {"name": folder.name, "folder": folder, "title": info["title"], "course": course_of(folder), "media": info["media"],
            "duration": duration, "words": info["words"], "passages": parts,
            "vectors": np.load(folder / "vectors.npy"),
            "times": frames["times"], "tile": frames["tile"], "columns": frames["columns"]}
