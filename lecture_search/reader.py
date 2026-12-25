"""An optional language model that reads the best passages and picks the one that answers.

It is a 4 GB download and takes some seconds per question, so search works without it.
It runs on ctranslate2, which speech to text already needs.
"""
import threading
from pathlib import Path

import numpy as np

MODEL = "jncraton/Qwen3-4B-Instruct-2507-ct2-int8"  # Qwen3 4B by Alibaba, Apache 2.0, converted to 8-bit ctranslate2
REVISION = "ab26c167dd687295980bbfc9f6b696f455b794c4"
FILES = ["config.json", "model.bin", "tokenizer.json", "vocabulary.json"]
SIZE = 4_043_000_000
WEIGHT = 0.05  # how much the model's choice adds to the search score. Set on the tuning half of eval/questions.json
CHOICES = 6

PICK = """A student is searching a recorded lecture. Question: "{question}"

Transcript excerpts:
{excerpts}

Which excerpt actually answers the question "{question}"? Prefer the one that gives the answer or explanation over one that only mentions the topic. Reply with the letter only."""


def find(download=False):
    """The model's folder, or None if it isn't on this computer yet."""
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, local_files_only=not download))
    except Exception:
        if download:
            raise
        return None


def on_disk():
    """Bytes downloaded so far."""
    from huggingface_hub.constants import HF_HUB_CACHE
    total = 0
    for path in (Path(HF_HUB_CACHE) / f"models--{MODEL.replace('/', '--')}" / "blobs").glob("*"):
        try:
            info = path.stat()
            total += info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size  # the size can be set before the data arrives
        except OSError:
            pass  # just renamed
    return total


class Reader:
    def __init__(self, folder):
        self.folder, self.model, self.lock = Path(folder), None, threading.Lock()

    def load(self):
        """The first question pays for this: some seconds, and about 5 GB of memory."""
        if self.model is None:
            import ctranslate2
            from tokenizers import Tokenizer
            self.tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
            self.model = ctranslate2.Generator(str(self.folder), device="cpu", compute_type="int8")

    def tokens(self, text):
        chat = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        return self.tokenizer.encode(chat, add_special_tokens=False).tokens

    def choose(self, question, texts):
        """How likely each text is the one that answers, adding up to 1."""
        with self.lock:
            self.load()
            letters = [chr(65 + i) for i in range(len(texts))]
            ids = [self.tokenizer.token_to_id(x) for x in letters]
            orders = [list(range(len(texts))), list(range(len(texts)))[::-1]]  # it leans toward the first ones, so ask both ways
            prompts = [self.tokens(PICK.format(question=question, excerpts="\n".join(
                f"{x}. {texts[i]}" for x, i in zip(letters, order)))) for order in orders]
            answers = self.model.generate_batch(prompts, max_length=1, sampling_topk=1, include_prompt_in_result=False,
                                                return_logits_vocab=True)
        total = np.zeros(len(texts))
        for order, answer in zip(orders, answers):
            logits = np.array(answer.logits[0]).reshape(-1)[ids]
            chance = np.exp(logits - logits.max())
            total[order] += chance / chance.sum() / len(orders)
        return total

    def agree(self, prompt):
        """How likely the model is to pick A over B."""
        with self.lock:
            self.load()
            ids = [self.tokenizer.token_to_id(x) for x in "AB"]
            answer = self.model.generate_batch([self.tokens(prompt)], max_length=1, sampling_topk=1,
                                               include_prompt_in_result=False, return_logits_vocab=True)[0]
        a, b = np.array(answer.logits[0]).reshape(-1)[ids]
        return float(1 / (1 + np.exp(b - a)))

    def write(self, prompt, length=200):
        with self.lock:
            self.load()
            answer = self.model.generate_batch([self.tokens(prompt)], max_length=length, sampling_topk=1,
                                               include_prompt_in_result=False, end_token="<|im_end|>")[0]
            return self.tokenizer.decode(answer.sequences_ids[0]).strip()
