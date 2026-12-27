"""Write a copy of the page that needs no server: search runs in the browser, on any static host.

The search model is too big to send to a visitor. The passages go through a smaller one here, and the
question goes through a 4 MB table trained to imitate that one. See the README for what that costs.
"""
import json
import re
import shutil
from pathlib import Path

import numpy as np

from .passages import sentences
from .tutor import Tutor

KEYWORD_WEIGHT = 0.15  # set on the tuning half of eval/questions.json
WEAK = 0.63            # set on real and unrelated questions: about 1 in 10 unrelated ones still gets no warning
HERE = Path(__file__).parent
# Some hosts serve the folder at /demo, not /demo/, and then its files look one level too high. The page
# writes the tag for site.js itself, because a plain tag would be fetched before the base is set.
SCRIPTS = r"""<script>
if (!/\/$|\.\w+$/.test(location.pathname)) document.head.append(Object.assign(document.createElement("base"), { href: location.pathname + "/" }));
document.write('<script src="site.js"><\/script>');
</script>
"""


def offer(example, recordings):
    """Split an example into its course, "" for any, and the question."""
    course, found, question = example.partition("=")
    return [course, question] if found and course in {r["course"] for r in recordings} - {""} else ["", example]


def export(recordings, out, words, youtube=None, credit="", credit_url="", examples=(), quiz=False):
    """youtube maps a recording's name to a video id. Without any, the recordings are copied into the site.

    An example is a question to offer visitors. "Math 54=what is a pivot" is only offered while Math 54 or
    everything is being searched.

    quiz adds the questions the tutor has written so far, but not how anyone answered them."""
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
        entry = {k: r[k] for k in ("name", "title", "course", "duration", "times", "tile", "columns")}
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
        if quiz:
            tutor = Tutor(r)
            entry["quiz"] = [[p["start"], p["end"], q["question"], q["answer"]] for p in tutor.parts
                             if (q := tutor.saved.get(tutor.key(p), {})).get("question")]
        course.append(entry)
        vectors.append(words.passages(r))
    np.round(np.concatenate(vectors) * 127).astype(np.int8).tofile(out / "passages.bin")
    words.table.tofile(out / "words.bin")
    (out / "course.json").write_text(json.dumps(
        {"course": course, "pieces": words.pieces(), "size": int(words.table.shape[1]),
         "weight": KEYWORD_WEIGHT, "weak": WEAK, "credit": {"text": credit, "url": credit_url}, "examples": [offer(e, recordings) for e in examples]}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    shutil.copy(HERE / "site.js", out)
    page = (HERE / "index.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(re.sub(r"<script>", lambda _: SCRIPTS + "<script>", page, count=1),
                                    encoding="utf-8")
    return out
