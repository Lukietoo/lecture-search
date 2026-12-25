"""A small table with one vector per word piece (minishlab/potion-base-8M, MIT license).

The exported page searches with it, and the full version uses it to double-check weak matches.
"""
import json
from pathlib import Path

import numpy as np

WORDS = "minishlab/potion-base-8M"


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
                folder = snapshot_download(WORDS, allow_patterns=files)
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
