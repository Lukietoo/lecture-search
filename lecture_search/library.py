"""One folder per recording: transcript.json, passages.json, vectors.npy."""
import json
import re
from pathlib import Path

import numpy as np

from .passages import passages, sentences


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "recording"


def folder_for(root, media):
    return Path(root) / slug(Path(media).stem)


def add(root, media, words, embedder):
    media = Path(media).resolve()
    folder = folder_for(root, media)
    if not words:
        raise SystemExit(f"No speech found in {media.name}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "transcript.json").write_text(json.dumps({"title": media.stem, "media": str(media), "words": words}))
    index(folder, embedder)
    return folder


def index(folder, embedder):
    """Build the searchable files from the transcript."""
    parts = passages(sentences(json.loads((folder / "transcript.json").read_text())["words"]))
    (folder / "passages.json").write_text(json.dumps(parts))
    np.save(folder / "vectors.npy", embedder.documents([p["text"] for p in parts]))


def load(root, name=None):
    """Load one recording by folder name, or the only one there is."""
    folders = sorted(p.parent for p in Path(root).glob("*/vectors.npy"))
    if name:
        folders = [f for f in folders if f.name == name]
    if len(folders) != 1:
        names = ", ".join(f.name for f in folders) or "none"
        raise SystemExit(f"Pick one recording with --in. Found: {names}")
    f = folders[0]
    info = json.loads((f / "transcript.json").read_text())
    return {"name": f.name, "title": info["title"], "media": info["media"], "words": info["words"],
            "passages": json.loads((f / "passages.json").read_text()), "vectors": np.load(f / "vectors.npy")}
