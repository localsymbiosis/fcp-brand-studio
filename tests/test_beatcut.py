"""Beat edit: shots on the beat from all footage, highlights unmuted over music."""
import subprocess
import wave

import numpy as np
import pytest

from studio import beatcut, music, render
from studio.project import Project

from .test_music import make_beat_track


@pytest.fixture
def proj(tmp_path):
    p = Project.init(tmp_path / "proj")
    raw = p.root / "raw"
    raw.mkdir(exist_ok=True)
    # two files, each three visibly different scenes of 4 s, with a tone as "speech"
    for name in ("a", "b"):
        subprocess.run(["ffmpeg", "-y", "-v", "error",
                        "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=4",
                        "-f", "lavfi", "-i", "smptebars=s=320x180:r=25:d=4",
                        "-f", "lavfi", "-i", "color=c=red:s=320x180:r=25:d=4",
                        "-f", "lavfi", "-i", "sine=f=440:d=12",
                        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]", "-map", "3:a",
                        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(raw / f"{name}.mp4")], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw / f"{name}.mp4"), "-ac", "1", "-ar", "16000",
                        str(raw / f"{name}.wav")], check=True)
    p.write_json(p.media_index_path, [{"id": n, "path": f"raw/{n}.mp4", "wav": f"raw/{n}.wav", "kind": "video",
                                       "duration": 12, "width": 320, "height": 180, "fps": 25, "has_audio": True}
                                      for n in ("a", "b")])
    p.write_json(p.transcript_path("a"), {"words": [
        {"w": "This", "s": 5.0, "e": 5.3}, {"w": "is", "s": 5.35, "e": 5.5}, {"w": "the", "s": 5.55, "e": 5.7},
        {"w": "line.", "s": 5.75, "e": 6.2}, {"w": "um", "s": 7.0, "e": 7.2},
        {"w": "Another", "s": 8.0, "e": 8.4}, {"w": "one.", "s": 8.45, "e": 8.9}]})
    mdir = music.music_dir(p)
    mdir.mkdir(parents=True, exist_ok=True)
    make_beat_track(mdir / "t.wav", bpm=120, seconds=30, offset=0.0)
    bt = music.beat_times(mdir / "t.wav", 120)
    music.save_sound(p, {"track": {"id": "t", "title": "T", "file": "t.wav", "bpm": 120, "duration": 30},
                         "beats": bt["beats"], "default_audio": "mute"})
    p.write_json(p.brief_path, {"title": "T", "target_length_s": 16})
    return p


def test_scenes_and_lines(proj):
    cuts = beatcut.scenes(proj, {"id": "a", "path": "raw/a.mp4"})
    assert any(abs(c - 4) < 0.1 for c in cuts) and any(abs(c - 8) < 0.1 for c in cuts)
    ls = beatcut.lines(proj)
    assert [x["text"] for x in ls] == ["This is the line.", "Another one."]


def test_beat_edit_cuts_on_the_beat_and_unmutes_only_highlights(proj, tmp_path):
    line = beatcut.lines(proj)[0]
    snd = music.save_sound(proj, {"highlights": [line]})
    rc = beatcut.build(proj, snd, shot_beats=4, log=lambda *_: None)
    kinds = [c["kind"] for c in rc["clips"]]
    assert kinds.count("highlight") == 1 and kinds.count("beat") >= 4
    grid = beatcut.timeline_grid(snd, 20)
    t = 0.0
    for c in rc["clips"]:  # every cut on a beat
        a, b = c["pieces"][0]
        t += b - a
        assert min(abs(g - t) for g in grid) < 0.02
        if c["kind"] == "beat":  # never across a scene change
            assert not any(a + 0.05 < x < b - 0.05 for x in (4.0, 8.0))
    edl = render.edit_list(proj, rc)
    mix = music.build_mix(proj, edl, rc, music.load_sound(proj), tmp_path / "mix.wav", final=False)
    with wave.open(str(mix)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)[:, 0].astype(float)
    # the 440 Hz "speech" is heard only inside the highlight
    hl = next(c for c in rc["clips"] if c["kind"] == "highlight")
    h0 = next(p for p in edl if p["clip"] == hl["id"])
    def tone(t0, t1):
        seg = x[int(t0 * sr):int(t1 * sr)]
        f = np.abs(np.fft.rfft(seg))
        k = int(440 * len(seg) / sr)
        return f[k - 2:k + 3].max() / (f.mean() + 1e-9)
    start = h0["rec_in"] + (line["s"] - h0["in"])
    assert tone(start + 0.2, start + 0.9) > 50
    first = edl[0]
    assert tone(first["rec_in"] + 0.2, first["rec_out"] - 0.2) < 20
    vid = render.render_final(proj, {"captions": False, "titles": False, "logo": False, "end_card": False,
                                     "grade_used": "natural", "kit_data": None},
                              {"resolution": "720", "quality": "standard", "captions": False}, log=lambda *_: None)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(vid)],
                               capture_output=True, text=True).stdout)
    assert abs(dur - edl[-1]["rec_out"]) < 0.15


def test_restore_talking_edit(proj):
    proj.write_json(proj.roughcut_path, {"clips": [], "questions": []})
    beatcut.build(proj, music.load_sound(proj), 2, log=lambda *_: None)
    assert beatcut.restore_talk(proj) == {"clips": [], "questions": []}
