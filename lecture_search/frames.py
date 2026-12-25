"""Keep one frame each time the picture changes, and read the text in it."""
import json
import subprocess

import numpy as np

SAMPLE_SECONDS = 5
MAX_GAP_SECONDS = 60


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


def sample(path, every=SAMPLE_SECONDS):
    """Yield (seconds, RGB frame) every few seconds."""
    size = frame_size(path)
    if not size:
        return
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-skip_frame", "noref", "-i", str(path), "-map", "0:v:0",
           "-vf", f"fps=1/{every}:round=up,scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        n = 0
        while len(data := process.stdout.read(w * h * 3)) == w * h * 3:
            yield n * every, np.frombuffer(data, np.uint8).reshape(h, w, 3)
            n += 1


def thumb(frame, size=32):
    """A tiny gray copy, for telling whether two frames differ."""
    gray = frame.mean(axis=2)
    h, w = gray.shape
    return gray[:h // size * size, :w // size * size].reshape(size, h // size, size, w // size).mean(axis=(1, 3))


def changes(frames, threshold=9, max_gap=MAX_GAP_SECONDS):
    """Keep a frame when it differs from the last kept one, or when a minute has passed."""
    last, last_time = None, None
    for time, frame in frames:
        small = thumb(frame)
        if last is None or np.abs(small - last).mean() > threshold or time - last_time >= max_gap:
            last, last_time = small, time
            yield time, frame


class Reader:
    """Reads printed and handwritten text with RapidOCR, on this computer."""
    def __init__(self):
        from rapidocr import RapidOCR
        self.engine = RapidOCR()

    def __call__(self, frame, sure=0.8):
        import cv2
        big = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if frame.shape[1] < 1200:
            big = cv2.resize(big, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        found = self.engine(big)
        return [t for t, s in zip(found.txts or [], found.scores or []) if s >= sure]
