"""Titles with motion presets (ASS via libass) and the movable, trimmable music clip."""
import subprocess

import numpy as np
import pytest

from studio import motion, music, render, styles

from .test_music import make_beat_track
from .test_pipeline import HAVE_FF, footage, project  # noqa: F401

pytestmark = pytest.mark.skipif(not HAVE_FF, reason="needs ffmpeg + espeak-ng")


def test_clean_fills_defaults_and_bounds():
    t = motion.clean({"text": "Hi", "at": -3, "dur": 0.1, "preset": "nope", "pos": "x", "size": "huge"})
    assert t["at"] == 0 and t["dur"] == 0.5 and t["preset"] == "fade" and t["pos"] == "lower-left" and t["size"] == "m"
    assert len(t["id"]) == 8
    L = motion.layout(dict(t, pos="lower-right", sub="Role"), 1920, 1080)
    assert L["an"] == 9 and L["x"] > 1700 and 600 < L["y"] < 1000 and L["sub"] > 0


def _frame_mean(ass: str, tmp_path, at: float, W=640, H=360) -> float:
    (tmp_path / "t.ass").write_text(ass)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:d=6:r=25",
                          "-vf", "ass=t.ass", "-ss", str(at), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, cwd=tmp_path, check=True).stdout
    return float(np.frombuffer(raw, dtype=np.uint8).mean())


@pytest.mark.parametrize("preset", list(motion.PRESETS))
def test_every_preset_draws_and_animates(preset, tmp_path):
    texts = [motion.clean({"id": "abc12345", "text": "Survey results 2026", "sub": "Field data", "at": 1.0, "dur": 3.0,
                           "preset": preset, "pos": "center", "size": "l"})]
    ass = styles.build_ass([], {}, [], {"captions": False, "titles": False}, 640, 360, texts=texts)
    assert "Style: Motion" in ass and "Dialogue:" in ass
    before, mid, after = (_frame_mean(ass, tmp_path, t) for t in (0.5, 3.0, 5.0))
    assert before == 0 and after == 0  # nothing outside the title's time
    assert mid > 1  # the title is on screen once its animation has played


def test_music_clip_moves_and_trims(project, tmp_path):  # noqa: F811
    rc = project.read_json(project.roughcut_path)
    edl = render.edit_list(project, rc)
    total = edl[-1]["rec_out"]
    assert total > 6
    mdir = music.music_dir(project)
    mdir.mkdir(parents=True, exist_ok=True)
    make_beat_track(mdir / "t.wav", seconds=40)
    music.save_sound(project, {"track": {"id": "t", "title": "T", "file": "t.wav", "duration": 40},
                               "default_audio": "mute", "music_start": 2.0, "music_offset": 5.0, "music_len": 3.0,
                               "music_fade_out": 0.0})
    snd = music.load_sound(project)
    assert music.music_span(snd, total, 40) == (2.0, 5.0, 3.0)
    assert music.beat_offset(snd) == 3.0
    out = music.build_mix(project, edl, rc, snd, tmp_path / "mix.wav", final=False)

    def vol(a, b):
        r = subprocess.run(["ffmpeg", "-v", "info", "-ss", str(a), "-t", str(b - a), "-i", str(out), "-af", "volumedetect",
                            "-f", "null", "-"], capture_output=True, text=True).stderr
        v = r.split("mean_volume:")[1].split("dB")[0].strip()
        return -200.0 if v == "-inf" else float(v)
    assert vol(0.2, 1.8) < -60  # before the music starts
    assert vol(2.5, 4.5) > -45  # the music clip
    assert vol(5.5, min(total, 6.5)) < -60  # after its trimmed end
    # "fill to the end" runs it out to the end of the edit
    assert music.music_span(dict(snd, music_len=None), total, 40)[2] == pytest.approx(total - 2.0)
