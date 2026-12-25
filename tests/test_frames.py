import json
import subprocess

import numpy as np

from lecture_search.frames import alike, attach, changes, notes, readable, sample, save, spelled


def flat(value):
    frame = np.full((48, 64, 3), value, np.uint8)
    frame[:, :32] //= 2
    return frame


def test_changes_keeps_new_pictures_and_one_every_half_minute():
    frames = [(t, flat(200 if 40 <= t < 60 else 50)) for t in range(0, 120, 5)]
    kept = [t for t, _ in changes(frames)]
    assert kept[0] == 0 and 40 in kept and 60 in kept
    assert max(b - a for a, b in zip(kept, kept[1:])) <= 30
    assert min(b - a for a, b in zip(kept, kept[1:])) >= 10


def test_blank_screens_are_skipped():
    assert list(changes([(0, np.zeros((48, 64, 3), np.uint8))])) == []


def slide(row):
    page = np.full((480, 640, 3), 255, np.uint8)
    page[row:row + 12, 60:400:8] = 0  # a short line of small text
    return page


def test_a_new_slide_with_little_text_is_kept():
    frames = [(t, slide(100 if t < 45 else 300)) for t in range(0, 100, 5)]
    assert 45 in [t for t, _ in changes(frames)]


def test_a_change_just_before_the_end_is_kept():
    assert [t for t, _ in changes([(0, flat(50)), (6, flat(200))])] == [0, 6]


def test_notes_merge_different_readings_of_one_line():
    found = notes([(10, ["intersection SnT"]), (20, ["intersechion SnT", "x=2"]), (30, ["intersection SnT", "Column Space"])])
    assert [(n["first"], n["last"], n["seen"], n["text"]) for n in found] == [
        (10, 30, 3, "intersection SnT"), (30, 30, 1, "Column Space")]


def test_readable_drops_scraps():
    assert readable("Row picture") and not readable("2x-y=0") and not readable("ab") and not readable("七十")


def test_misread_words_are_fixed_from_speech():
    assert spelled("intersechion SnT", {"intersection", "matrix"}) == "intersection SnT"
    assert spelled("zebra crossing", {"matrix"}) == "zebra crossing"
    assert alike("", "a") == 0


def test_lines_go_to_the_passage_where_they_were_written():
    p = [{"start": 0, "end": 30, "text": "a"}, {"start": 100, "end": 130, "text": "b"}]
    attach(p, [{"first": 110, "last": 300, "seen": 3, "text": "Column Space"}, {"first": 5, "last": 5, "seen": 1, "text": "blurry"}])
    assert "board" not in p[0] and p[1]["board"] == ["Column Space"]


def test_save_writes_pictures_and_audio_has_none(tmp_path):
    video, audio = tmp_path / "v.mp4", tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=45:size=320x240:rate=5", str(video)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=2", str(audio)], check=True)
    data = save(video, tmp_path)
    assert data["tile"] == [96, 72] and (tmp_path / "sheet.jpg").exists()
    assert len(list((tmp_path / "frames").iterdir())) == len(data["times"]) >= 2
    assert json.loads((tmp_path / "frames.json").read_text())["times"] == data["times"]
    assert list(sample(audio)) == []
