"""One folder per recording: transcript.json, passages.json, vectors.npy."""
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


def index(folder, embedder):
    """Build the searchable files from the transcript, and from what was written, if it was read."""
    parts = passages(sentences(json.loads((folder / "transcript.json").read_text())["words"]))
    pictures = folder / "frames.json"
    if pictures.exists():
        attach(parts, notes(json.loads(pictures.read_text())["readings"]))
    (folder / "passages.json").write_text(json.dumps(parts))
    np.save(folder / "vectors.npy", embedder.documents([p["text"] for p in parts]))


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
    return {"name": folder.name, "folder": folder, "title": info["title"], "media": info["media"],
            "duration": duration, "words": info["words"], "passages": parts,
            "vectors": np.load(folder / "vectors.npy"),
            "times": frames["times"], "tile": frames["tile"], "columns": frames["columns"]}
