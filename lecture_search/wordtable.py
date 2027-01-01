"""A small table with one vector per word piece (minishlab/potion-base-8M, MIT license).

The full version uses it to double-check weak matches. The exported page searches with QuestionTable,
the same idea with vectors trained to agree with a small search model.
"""
import json
from pathlib import Path

import numpy as np

WORDS = "minishlab/potion-base-8M"
SMALL = "BAAI/bge-small-en-v1.5"  # MIT license. A table trained on the full search model did no better on a page


class WordTable:
    """Meaning as the average of word piece vectors. site.js does the same for the question."""

    def __init__(self, folder=None, size=None):
        """`size` keeps only the first numbers of each vector. They are sorted by how much they matter."""
        from tokenizers import Tokenizer
        if folder is None:
            from huggingface_hub import snapshot_download
            files = ["tokenizer.json", "model.safetensors"]
            try:  # quiet and offline once it is on this computer
                folder = snapshot_download(WORDS, allow_patterns=files, local_files_only=True)
                missing = not all((Path(folder) / f).exists() for f in files)
            except FileNotFoundError:
                missing = True
            if missing:
                try:
                    folder = snapshot_download(WORDS, allow_patterns=files)
                except Exception as e:  # no internet, a proxy, a firewall: all mean it can't be had now
                    raise fetch_failed(WORDS, e) from None
        self.tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.unknown = self.tokenizer.token_to_id("[UNK]")
        vectors = tensor(Path(folder) / "model.safetensors", "embeddings").astype(np.float32)[:, :size]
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

    def passages(self, recording):
        return self.documents([p["text"] for p in recording["passages"]])

    def pieces(self):
        """Word pieces in the order of the table."""
        vocabulary = self.tokenizer.get_vocab()
        return sorted(vocabulary, key=vocabulary.get)


class QuestionTable(WordTable):
    """Turns a question into nearly what a small search model makes of it. eval/train_web_model.py made the file.

    The passages go through the small model itself, once, when the page is exported."""

    def __init__(self, folder=None):
        super().__init__(folder)
        with np.load(Path(__file__).with_name("questions.npz")) as made:
            self.table, self.turn = made["table"], made["turn"]
        self.model = None

    def passages(self, recording):
        if self.model is None:
            from fastembed import TextEmbedding
            try:
                self.model = TextEmbedding(SMALL)
            except ValueError as e:  # fastembed's answer when no source could be reached
                raise fetch_failed(SMALL, e) from None
        return np.array(list(self.model.embed([p["text"] for p in recording["passages"]])), dtype=np.float32) @ self.turn


def fetch_failed(name, error):
    """One plain line instead of a traceback when a model can't be downloaded."""
    return SystemExit(f"Could not get the model {name}. The first run downloads it from Hugging Face, "
                      f"so it needs an internet connection once.\n{error}")


def tensor(path, name):
    """Read one tensor from a safetensors file."""
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    about = json.loads(raw[8:8 + size])[name]
    first, last = about["data_offsets"]
    kind = {"F32": np.float32, "F16": np.float16}[about["dtype"]]
    return np.frombuffer(raw[8 + size + first:8 + size + last], kind).reshape(about["shape"])
