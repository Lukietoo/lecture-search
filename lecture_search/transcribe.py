"""Speech to text on this computer, with a time for every word."""
import subprocess

import numpy as np

RATE = 16000


def load_audio(path):
    """Decode any media file to 16 kHz mono floats with ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
           "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise SystemExit("ffmpeg is not installed. On a Mac: brew install ffmpeg")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"Could not read audio from {path}: {e.stderr.decode().strip()}")
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def transcribe(path, model="small.en", on_progress=None):
    """Return a list of [start, end, word] for the whole recording."""
    from faster_whisper import WhisperModel

    audio = load_audio(path)
    whisper = WhisperModel(model, device="cpu", compute_type="int8")
    segments, info = whisper.transcribe(audio, word_timestamps=True, vad_filter=True, beam_size=1)
    words = []
    for segment in segments:
        words += [[round(w.start, 2), round(w.end, 2), w.word] for w in segment.words]
        if on_progress:
            on_progress(segment.end, info.duration)
    return words
