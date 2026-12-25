"""Turn timed words into sentences, and sentences into overlapping passages."""

ENDINGS = (".", "?", "!")


def sentences(words, max_words=40):
    """Group [start, end, word] into sentences. Very long ones are cut at max_words."""
    out, current = [], []
    for word in words:
        current.append(word)
        if word[2].strip().endswith(ENDINGS) or len(current) >= max_words:
            out.append(_join(current))
            current = []
    if current:
        out.append(_join(current))
    return out


def _join(words):
    return {"start": words[0][0], "end": words[-1][1], "text": "".join(w[2] for w in words).strip()}


def passages(sents, seconds=40, step_seconds=15):
    """Windows of whole sentences, about `seconds` long, starting every `step_seconds` or so."""
    out, last_start = [], None
    for i, first in enumerate(sents):
        if last_start is not None and first["start"] - last_start < step_seconds:
            continue
        j = i
        while j + 1 < len(sents) and sents[j + 1]["end"] - first["start"] <= seconds:
            j += 1
        out.append({"start": first["start"], "end": sents[j]["end"], "first": i, "last": j,
                    "text": " ".join(s["text"] for s in sents[i:j + 1])})
        last_start = first["start"]
        if j == len(sents) - 1:
            break
    return out
