"""An optional language model that reads the best passages and picks the one that answers.

It is a download of some gigabytes and takes some seconds per question, so search works without it.
It runs on ctranslate2, which speech to text already needs. That took over a minute per question on a small Mac,
so Macs with Apple silicon run the same model with MLX instead.
"""
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MAC = sys.platform == "darwin" and platform.machine() == "arm64" and sys.version_info >= (3, 11)  # MLX needs 3.11
# Qwen3 4B by Alibaba, Apache 2.0. For Macs it is converted to 6-bit MLX, for the rest to 8-bit ctranslate2.
# A 4-bit one chose passages as well but graded quiz answers worse.
if MAC:
    MODEL = "mlx-community/Qwen3-4B-Instruct-2507-6bit"
    REVISION = "783506c0297bb0e37d9f53ba10e4f821a4c0c76a"
    FILES = ["*.json", "*.jinja", "model.safetensors", "merges.txt"]
    SIZE, MEMORY = 3_285_000_000, 4_000_000_000
else:
    MODEL = "jncraton/Qwen3-4B-Instruct-2507-ct2-int8"
    REVISION = "ab26c167dd687295980bbfc9f6b696f455b794c4"
    FILES = ["config.json", "model.bin", "tokenizer.json", "vocabulary.json"]
    SIZE, MEMORY = 4_043_000_000, 5_000_000_000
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


class OnProcessor:
    """ctranslate2, on the computer's main processor. About 5 GB of memory."""
    def __init__(self, folder):
        import ctranslate2
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.model = ctranslate2.Generator(str(folder), device="cpu", compute_type="int8")

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).tokens

    def scores(self, prompts, words):
        """For each prompt, how strongly the model wants to answer with each of the words."""
        ids = [self.tokenizer.token_to_id(x) for x in words]
        answers = self.model.generate_batch([self.tokens(p) for p in prompts], max_length=1, sampling_topk=1,
                                            include_prompt_in_result=False, return_logits_vocab=True)
        return [np.array(a.logits[0]).reshape(-1)[ids] for a in answers]

    def write(self, prompt, length):
        answer = self.model.generate_batch([self.tokens(prompt)], max_length=length, sampling_topk=1,
                                           include_prompt_in_result=False, end_token="<|im_end|>")[0]
        return self.tokenizer.decode(answer.sequences_ids[0])


class OnMac:
    """MLX, on the graphics chip of an Apple silicon Mac. About 4 GB of memory."""
    def __init__(self, folder):
        import mlx.core as mx
        from mlx_lm import generate, load
        self.mx, self.generate = mx, generate
        mx.set_cache_limit(256 * 1024 * 1024)  # otherwise it holds on to gigabytes between questions
        self.model, self.tokenizer = load(str(folder))

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def scores(self, prompts, words):
        ids = [self.tokenizer.convert_tokens_to_ids(x) for x in words]
        return [np.array(self.model(self.mx.array([self.tokens(p)]))[0, -1].astype(self.mx.float32))[ids] for p in prompts]

    def write(self, prompt, length):
        return self.generate(self.model, self.tokenizer, prompt=self.tokens(prompt), max_tokens=length)


class Reader:
    def __init__(self, folder):
        self.folder, self.model = Path(folder), None
        self.thread = ThreadPoolExecutor(1)  # MLX only works on the thread that loaded the model, and one question at a time is enough

    def run(self, method, *args):
        """The first question also pays for loading the model."""
        def work():
            if self.model is None:
                self.model = (OnMac if MAC else OnProcessor)(self.folder)
            return getattr(self.model, method)(*args)
        return self.thread.submit(work).result()

    @staticmethod
    def chat(text):
        return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"

    def choose(self, question, texts):
        """How likely each text is the one that answers, adding up to 1."""
        letters = [chr(65 + i) for i in range(len(texts))]
        orders = [list(range(len(texts))), list(range(len(texts)))[::-1]]  # it leans toward the first ones, so ask both ways
        prompts = [self.chat(PICK.format(question=question, excerpts="\n".join(
            f"{x}. {texts[i]}" for x, i in zip(letters, order)))) for order in orders]
        total = np.zeros(len(texts))
        for order, scores in zip(orders, self.run("scores", prompts, letters)):
            chance = np.exp(scores - scores.max())
            total[order] += chance / chance.sum() / len(orders)
        return total

    def agree(self, prompt):
        """How likely the model is to pick A over B."""
        a, b = self.run("scores", [self.chat(prompt)], "AB")[0]
        return float(1 / (1 + np.exp(b - a)))

    def write(self, prompt, length=200):
        return self.run("write", self.chat(prompt), length).strip()
