import json
from pathlib import Path

import numpy as np

from gym_sensei import reels

SPEC = Path(__file__).resolve().parents[1] / "assets" / "reels" / "gym_sensei" / "day01.json"


def test_cue_uses_spoken_word_time_and_falls_back():
    words = [{"text": "Gym", "start": 0.1, "end": 0.3}, {"text": "membership", "start": 0.35, "end": 0.9}]
    assert reels._cue("membership", words, 0.0, 2.0, 0.5) == 0.35
    assert reels._cue("missing", words, 0.0, 2.0, 0.5) == 0.5
    assert reels._cue(None, words, 0.0, 0.4, 0.5) == 0.30000000000000004 or reels._cue(None, words, 0.0, 0.4, 0.5) < 0.4


def test_music_matches_length_and_stays_in_range():
    beats = [{"scene": "punch", "start": 0.0, "cue_t": 0.2}, {"scene": "exercise", "start": 1.0, "cue_t": 1.2}]
    voice = np.zeros(int(3 * reels.RATE), np.float32)
    m = reels.music(beats, 3.0, voice)
    assert len(m) == int(3 * reels.RATE)
    assert np.isfinite(m).all() and np.abs(m).max() < 2


def test_spec_scenes_are_known_and_cues_are_spoken():
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    known = {"checklist", "checklist_fail", "punch", "logo", "day", "cross", "versus", "swap", "exercise", "wall",
             "mirror", "delivery", "words", "comment", "outro"}
    for b in spec["beats"]:
        assert b["scene"] in known
        if b.get("cue"):
            assert reels._tokens(b["cue"])[0] in reels._tokens(b["say"])


def test_srt_lists_every_beat():
    beats = [{"say": "Hello", "start": 0, "speech_end": 1.25}, {"say": "Bye", "start": 1.4, "speech_end": 2.0}]
    srt = reels._srt(beats)
    assert "00:00:01,250" in srt and srt.count("-->") == 2


CHAR = SPEC.parent


def test_writer_validation_flags_bad_cues_poses_and_scenes():
    from gym_sensei.reels.writer import validate

    good = {"beats": [{"say": "दस squats करो", "scene": "exercise", "step": 1, "value": "10", "unit": "REPS",
                       "label": "SQUATS", "actor": ["squat_stand", "squat_down"]}] * 6}
    assert validate(good, CHAR) == []
    bad = {"beats": [{"say": "दस squats करो", "scene": "cross", "text": "EGO", "cue": "ego", "actor": "moonwalk"},
                     {"say": "hello", "scene": "dance"}] * 3}
    problems = " ".join(validate(bad, CHAR))
    assert "cue 'ego'" in problems and "moonwalk" in problems and "unknown scene" in problems


def test_render_pauses_on_unresolved_review(tmp_path):
    import pytest

    from gym_sensei.domain.errors import FatalError

    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    spec["review"] = ["Line 3: unsupported claim"]
    p = tmp_path / "x.json"
    p.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(FatalError, match="unresolved fact-check"):
        reels.render(p, tmp_path / "out")


def test_split_narration_finds_each_line(tmp_path):
    rate = reels.RATE
    parts, starts, t = [], [], 0.0
    for k, secs in enumerate([1.2, 2.0, 0.8, 1.6]):
        starts.append(t)
        tone = 0.3 * np.sin(2 * np.pi * (180 + 40 * k) * np.arange(int(secs * rate)) / rate)
        parts += [tone, np.zeros(int(0.35 * rate))]
        t += secs + 0.35
    wav = tmp_path / "n.wav"
    reels._write(wav, np.concatenate(parts).astype(np.float32))
    spans = reels.split_narration(wav, ["a" * 12, "b" * 20, "c" * 8, "d" * 16], tmp_path)
    assert len(spans) == 4
    for (s, e), real in zip(spans[1:], starts[1:]):
        assert real - 0.4 < s < real + 0.05


def test_srt_cues_never_overlap():
    beats = [{"say": "a", "start": 0.0, "speech_end": 2.75}, {"say": "b", "start": 2.71, "speech_end": 4.5}]
    srt = reels._srt(beats)
    assert "00:00:02,709" in srt and "00:00:02,710 --> 00:00:04,500" in srt
