"""Speech to text on this computer, with a time for every word."""
import json
import subprocess
from pathlib import Path

import numpy as np

RATE = 16000


def load_audio(path):
    """Decode any media file to 16 kHz mono with ffmpeg. It stays 16-bit, since three hours as floats is 700 MB."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
           "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise SystemExit("ffmpeg is not installed. On a Mac: brew install ffmpeg")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"Could not read audio from {path}: {e.stderr.decode().strip()}")
    return np.frombuffer(raw, np.int16)


def cut_points(audio, chunk_seconds=300, search_seconds=15):
    """Where to cut the audio into chunks: the quietest quarter second near each boundary."""
    size, reach, window = chunk_seconds * RATE, search_seconds * RATE, RATE // 4
    cuts = [0]
    while len(audio) - cuts[-1] > size + reach:
        low = cuts[-1] + size - reach
        near = audio[low:low + 2 * reach].astype(np.float32)
        loud = np.square(near[:len(near) // window * window]).reshape(-1, window).mean(axis=1)
        cuts.append(low + int(loud.argmin()) * window + window // 2)
    return cuts + [len(audio)]


def fingerprint(path, model):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns, model]


def downloaded(model):
    """Whether the speech model is already on this computer."""
    from faster_whisper.utils import download_model
    try:
        download_model(model, local_files_only=True)
        return True
    except Exception:
        return False


def transcribe(path, model="small.en", on_progress=None, partial=None, whisper=None):
    """Return a list of [start, end, word] for the whole recording.

    Finished chunks are saved to the file `partial`, so a run that was stopped picks up there.
    """
    audio = load_audio(path)
    cuts = cut_points(audio)
    key, words, done = fingerprint(path, model), [], 0
    if partial and partial.exists():
        saved = json.loads(partial.read_text())
        if saved["key"] == key:
            words, done = saved["words"], saved["done"]
    if done < len(cuts) - 1 and whisper is None:
        from faster_whisper import WhisperModel
        whisper = WhisperModel(model, device="cpu", compute_type="int8")
    for i in range(done, len(cuts) - 1):
        offset = cuts[i] / RATE
        segments, _ = whisper.transcribe(audio[cuts[i]:cuts[i + 1]].astype(np.float32) / 32768, word_timestamps=True,
                                         vad_filter=True, beam_size=1)
        for segment in segments:
            words += [[round(w.start + offset, 2), round(w.end + offset, 2), w.word] for w in segment.words]
            if on_progress:
                on_progress(segment.end + offset, len(audio) / RATE)
        if partial:
            partial.parent.mkdir(parents=True, exist_ok=True)
            draft = partial.with_suffix(".tmp")
            draft.write_text(json.dumps({"key": key, "done": i + 1, "words": words}))
            draft.replace(partial)
    return words
