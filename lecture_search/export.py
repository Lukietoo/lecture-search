"""Write a copy of the page that needs no server: search runs in the browser, on any static host.

The full search model is too big to send to a visitor, so this uses a table with one vector per
word piece (minishlab/potion-base-8M, MIT license, 8 MB here). See the README for what that costs.
"""
import json
import re
import shutil
from pathlib import Path

import numpy as np

from .passages import sentences

WORDS = "minishlab/potion-base-8M"
KEYWORD_WEIGHT = 0.5   # set on the tuning half of eval/questions.json
WEAK = 0.48            # real questions scored 0.54 or more, unrelated ones 0.42 or less
HERE = Path(__file__).parent


class WordTable:
    """Meaning as the average of word piece vectors. site.js does the same for the question."""

    def __init__(self, folder=None):
        from tokenizers import Tokenizer
        if folder is None:
            from huggingface_hub import snapshot_download
            folder = snapshot_download(WORDS, allow_patterns=["tokenizer.json", "model.safetensors"])
        self.tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.unknown = self.tokenizer.token_to_id("[UNK]")
        vectors = tensor(Path(folder) / "model.safetensors", "embeddings").astype(np.float32)
        self.scale = np.abs(vectors).max() / 127
        self.table = np.round(vectors / self.scale).astype(np.int8)

    def documents(self, texts):
        out = np.zeros((len(texts), self.table.shape[1]), np.float32)
        for row, text in zip(out, texts):
            ids = [i for i in self.tokenizer.encode(text, add_special_tokens=False).ids if i != self.unknown]
            if ids:
                row[:] = self.table[ids].astype(np.float32).sum(axis=0)
                row /= max(np.linalg.norm(row), 1e-9)
        return out

    def pieces(self):
        """Word pieces in the order of the table."""
        vocabulary = self.tokenizer.get_vocab()
        return sorted(vocabulary, key=vocabulary.get)


def tensor(path, name):
    """Read one tensor from a safetensors file."""
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    about = json.loads(raw[8:8 + size])[name]
    first, last = about["data_offsets"]
    kind = {"F32": np.float32, "F16": np.float16}[about["dtype"]]
    return np.frombuffer(raw[8 + size + first:8 + size + last], kind).reshape(about["shape"])


def export(recordings, out, words, youtube=None, credit="", credit_url="", examples=()):
    """youtube maps a recording's name to a video id. Without any, the recordings are copied into the site."""
    youtube = youtube or {}
    unknown = set(youtube) - {r["name"] for r in recordings}
    if unknown:
        raise SystemExit(f"No recording called {', '.join(sorted(unknown))}")
    if youtube and len(youtube) < len(recordings):
        raise SystemExit("Give a YouTube video for every recording, or for none of them")
    out = Path(out)
    (out / "files").mkdir(parents=True, exist_ok=True)
    course, vectors = [], []
    for r in recordings:
        folder = out / "files" / r["name"]
        folder.mkdir(exist_ok=True)
        if r["times"]:
            shutil.copy(r["folder"] / "sheet.jpg", folder)
            shutil.copytree(r["folder"] / "frames", folder / "frames", dirs_exist_ok=True)
        entry = {k: r[k] for k in ("name", "title", "duration", "times", "tile", "columns")}
        if r["name"] in youtube:
            entry["youtube"] = youtube[r["name"]]
        else:
            media = Path(r["media"])
            if not media.is_file():
                raise SystemExit(f"{media} is gone, so it can't be copied into the site")
            entry["media"] = "media" + media.suffix.lower()
            shutil.copy(media, folder / entry["media"])
        entry["lines"] = [[s["start"], s["end"], s["text"]] for s in sentences(r["words"])]
        entry["passages"] = [[p["start"], p["end"], p["text"], p.get("board", [])] for p in r["passages"]]
        course.append(entry)
        vectors.append(words.documents([p["text"] for p in r["passages"]]))
    np.round(np.concatenate(vectors) * 127).astype(np.int8).tofile(out / "passages.bin")
    words.table.tofile(out / "words.bin")
    (out / "course.json").write_text(json.dumps(
        {"course": course, "pieces": words.pieces(), "size": int(words.table.shape[1]),
         "weight": KEYWORD_WEIGHT, "weak": WEAK, "credit": {"text": credit, "url": credit_url}, "examples": list(examples)}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    shutil.copy(HERE / "site.js", out)
    page = (HERE / "index.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(re.sub(r"<script>", '<script src="site.js"></script>\n<script>', page, count=1),
                                    encoding="utf-8")
    return out
