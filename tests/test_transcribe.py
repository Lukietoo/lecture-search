import subprocess
from types import SimpleNamespace as NS

import numpy as np
import pytest

from lecture_search.transcribe import RATE, cut_points, transcribe


def test_cuts_land_in_the_quiet_part():
    audio = np.random.default_rng(0).normal(0, 0.2, 30 * RATE).astype(np.float32)
    audio[int(11.5 * RATE):int(12.5 * RATE)] = 0
    cuts = cut_points(audio, chunk_seconds=10, search_seconds=3)
    assert cuts[0] == 0 and cuts[-1] == len(audio)
    assert 11.5 * RATE <= cuts[1] <= 12.5 * RATE
    assert all(a < b for a, b in zip(cuts, cuts[1:]))


def test_short_audio_is_one_chunk():
    assert cut_points(np.zeros(RATE)) == [0, RATE]


class FakeWhisper:
    """Says one word per chunk, and can be told to fail part way."""
    def __init__(self, fail_at=None):
        self.calls, self.fail_at = 0, fail_at

    def transcribe(self, audio, **_):
        if self.calls == self.fail_at:
            raise KeyboardInterrupt
        self.calls += 1
        assert audio.dtype == np.float32 and 0.01 < np.abs(audio).max() <= 1
        word = NS(start=1.0, end=1.5, word=" hi.")
        return [NS(end=1.5, words=[word])], None


@pytest.fixture
def tone(tmp_path):
    path = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1000:sample_rate=8000", str(path)], check=True)
    return path


def test_stopped_run_continues_where_it_left_off(tone, tmp_path):
    partial = tmp_path / "lib" / "partial.json"
    with pytest.raises(KeyboardInterrupt):
        transcribe(tone, partial=partial, whisper=FakeWhisper(fail_at=2))
    second = FakeWhisper()
    resumed = transcribe(tone, partial=partial, whisper=second)
    whole = FakeWhisper()
    assert resumed == transcribe(tone, whisper=whole)
    assert second.calls == whole.calls - 2
    assert resumed[1][0] > 280  # times are for the whole file, not the chunk


def test_partial_from_another_model_is_ignored(tone, tmp_path):
    partial = tmp_path / "partial.json"
    transcribe(tone, model="a", partial=partial, whisper=FakeWhisper())
    again = FakeWhisper()
    transcribe(tone, model="b", partial=partial, whisper=again)
    assert again.calls > 0
