"""Keep one frame each time the picture changes, and read the text in it."""
import json
import logging
import subprocess
from collections import deque

import numpy as np

MIN_GAP_SECONDS = 10
MAX_GAP_SECONDS = 30


def frame_size(path, limit=960):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:stream_disposition=attached_pic", "-of", "json", str(path)],
                         capture_output=True, check=True, text=True).stdout
    streams = json.loads(out).get("streams", [])
    if not streams or streams[0].get("disposition", {}).get("attached_pic"):
        return None  # audio only, or audio with cover art
    w, h = streams[0]["width"], streams[0]["height"]
    scale = min(1, limit / w)
    return round(w * scale / 2) * 2, round(h * scale / 2) * 2


def key_times(path):
    """Times of the frames that can be decoded on their own, which makes reading them fast."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
                          "-of", "csv=p=0", str(path)], capture_output=True, check=True, text=True).stdout
    rows = (line.split(",") for line in out.splitlines())
    return sorted(float(r[0]) for r in rows if len(r) > 1 and "K" in r[1] and r[0] != "N/A")


def sample(path, every=5):
    """Yield (seconds, RGB frame) every few seconds. Yields nothing for audio files."""
    size = frame_size(path)
    if not size:
        return
    w, h = size
    times = key_times(path)
    dense = len(times) > 1 and max(np.diff(times)) <= 2 * MIN_GAP_SECONDS
    picture = f"scale={w}:{h}" if dense else f"fps=1/{every}:round=up,scale={w}:{h}"
    cmd = ["ffmpeg", "-v", "error", *(["-skip_frame", "nokey"] if dense else []), "-i", str(path), "-map", "0:v:0",
           "-vf", picture, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        n = 0
        while len(data := process.stdout.read(w * h * 3)) == w * h * 3:
            time = (times[n] if n < len(times) else times[-1]) if dense else n * every
            yield round(time, 2), np.frombuffer(data, np.uint8).reshape(h, w, 3)
            n += 1


def thumb(frame, size=32):
    """A tiny gray copy, for telling whether two frames differ."""
    gray = frame.mean(axis=2)
    h, w = gray.shape
    return gray[:h // size * size, :w // size * size].reshape(size, h // size, size, w // size).mean(axis=(1, 3))


def changes(frames, threshold=9, min_gap=MIN_GAP_SECONDS, max_gap=MAX_GAP_SECONDS):
    """Keep a frame when it differs from the last kept one, or when half a minute has passed.

    A new slide of black text on white changes few pixels, while a person walking changes many.
    So when the picture normally holds still, a change in any one spot counts.
    """
    kept, kept_time, before, waiting = None, None, None, None
    moves = deque(maxlen=20)
    for time, frame in frames:
        small = thumb(frame)
        if small.std() < 1:
            continue  # a blank screen, such as a fade to black
        still = len(moves) < 3 or np.median(moves) < 0.3
        if before is not None:
            moves.append(np.abs(small - before).mean())
        before = small
        difference = None if kept is None else np.abs(small - kept)
        changed = kept is None or difference.mean() > threshold or (still and difference.max() > 5)
        if kept is not None and time - kept_time < min_gap:
            waiting = (time, frame) if changed else None
            continue
        waiting = None
        if changed or time - kept_time >= max_gap:
            kept, kept_time = small, time
            yield time, frame
    if waiting:
        yield waiting  # the recording ended soon after its last change


class Reader:
    """Reads printed and handwritten text with RapidOCR, on this computer."""
    def __init__(self):
        from rapidocr import RapidOCR
        logging.disable(logging.INFO)  # it announces every model file
        self.engine = RapidOCR()
        logging.disable(logging.NOTSET)
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)

    def __call__(self, frame, sure=0.8):
        import cv2
        big = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if frame.shape[1] < 1200:
            big = cv2.resize(big, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        found = self.engine(big)
        return [t for t, s in zip(found.txts or [], found.scores or []) if s >= sure]


def pairs(text):
    """Letter pairs, a spelling-tolerant way to compare what was read from handwriting."""
    clean = "".join(c for c in text.lower() if c.isalnum())
    return {clean[i:i + 2] for i in range(len(clean) - 1)}


def alike(a, b):
    a, b = pairs(a), pairs(b)
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def readable(line):
    """Worth searching: at least five letters, mostly in real-looking words."""
    letters = sum(c.isascii() and c.isalpha() for c in line)
    return letters >= 5 and letters >= 0.6 * len(line.replace(" ", ""))


def notes(readings, same=0.6, forget_seconds=600):
    """Merge what was read in each frame into notes: one per written line, with when it was first and last seen.

    readings is a list of (seconds, [line, ...]). The same line is read slightly differently each time,
    so the version kept is the one most like all the others.
    """
    groups = []
    for time, lines in readings:
        for line in filter(readable, lines):
            best, score = None, same
            for g in groups:
                if time - g["last"] <= forget_seconds and (s := alike(line, g["reads"][-1])) >= score:
                    best, score = g, s
            if best:
                best["last"] = time
                best["reads"].append(line)
            else:
                groups.append({"first": time, "last": time, "reads": [line]})
    out = []
    for g in groups:
        reads = g["reads"]
        text = max(reads, key=lambda r: (sum(alike(r, other) for other in reads), len(r)))
        out.append({"first": g["first"], "last": g["last"], "seen": len(reads), "text": text})
    return out


def spelled(line, vocabulary):
    """Fix misread words with words that were said out loud: "intersechion" becomes "intersection"."""
    out = []
    for word in line.split():
        core = word.strip(".,:;?!()").lower()
        if len(core) >= 5 and core.isalpha() and core not in vocabulary:
            close = max(vocabulary, key=lambda v: alike(core, v), default="")
            if alike(core, close) >= 0.7:
                word = close
        out.append(word)
    return " ".join(out)


def attach(passages, found, before=5, after=15):
    """Give each passage the lines that were first written while it was being said."""
    vocabulary = {w.strip(".,:;?!()\"'") for p in passages for w in p["text"].lower().split()}
    vocabulary = {w for w in vocabulary if len(w) >= 5 and w.isalpha()}
    steady = [dict(n, text=spelled(n["text"], vocabulary)) for n in found if n["seen"] >= 2]
    for p in passages:
        lines = [n["text"] for n in steady if p["start"] - before <= n["first"] <= p["end"] + after]
        if lines:
            p["board"] = lines
    return passages


def save(path, folder, reader=None, on_progress=None):
    """Write pictures (frames/N.jpg), a sheet of small ones for the wall, and frames.json."""
    import cv2

    kept, readings, small = [], [], []
    pictures = folder / "frames"
    pictures.mkdir(exist_ok=True)
    for n, (time, frame) in enumerate(changes(sample(path))):
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        cv2.imwrite(str(pictures / f"{n}.jpg"), cv2.resize(bgr, (480, round(480 * h / w)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
        small.append(cv2.resize(bgr, (96, round(96 * h / w)), interpolation=cv2.INTER_AREA))
        kept.append(time)
        if reader:
            readings.append((time, reader(frame)))
        if on_progress:
            on_progress(time)
    if small:
        columns, (h, w) = 20, small[0].shape[:2]
        sheet = np.zeros((-(-len(small) // columns) * h, columns * w, 3), np.uint8)
        for n, picture in enumerate(small):
            y, x = n // columns * h, n % columns * w
            sheet[y:y + h, x:x + w] = picture
        cv2.imwrite(str(folder / "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    size = [small[0].shape[1], small[0].shape[0]] if small else None
    data = {"times": kept, "tile": size, "columns": 20, "readings": readings}
    (folder / "frames.json").write_text(json.dumps(data))
    return data
