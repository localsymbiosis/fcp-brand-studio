"""Jams: best parts of a live recording, its own sound unbroken, players in frame."""
import json
import subprocess

import numpy as np
import pytest

from studio import analyze, jam, music, render
from studio.app import Library

from .test_modes import make_song
from .test_pipeline import HAVE_FF

pytestmark = pytest.mark.skipif(not HAVE_FF, reason="needs ffmpeg + espeak-ng")


def make_jam(d, seconds=64):
    """A wide shot with a 120 BPM jam on its sound: quiet, then loud from 32 s."""
    song = make_song(d / "jam.wav", seconds=seconds, loud=(32, seconds))
    f = d / "Back yard jam.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=640x360:r=25:d={seconds}",
                    "-i", str(song), "-map", "0:v", "-map", "1:a", "-shortest", "-c:v", "libx264", "-preset",
                    "ultrafast", "-c:a", "aac", "-b:a", "192k", str(f)], check=True)
    return f, song


def fake_players(p, mid, xs=(0.3, 0.7), seconds=64):
    """What Apple Vision reports for two seated players (one doubled up now and then)."""
    frames = []
    for k in range(int(seconds * 2)):
        boxes = [{"kind": "person", "x": x - 0.09, "y": 0.2, "w": 0.18, "h": 0.7, "c": 0.8} for x in xs]
        if k % 7 == 0:
            boxes.append({"kind": "person", "x": xs[0] - 0.1, "y": 0.2, "w": 0.3, "h": 0.7, "c": 0.5})
        frames.append({"t": k * 0.5, "boxes": boxes})
    m = next(m for m in p.read_json(p.media_index_path) if m["id"] == mid)
    out = {"path": m["path"], "frames": frames, "players": jam.cluster(frames)}
    p.write_json(p.work / "jam" / f"{mid}.subjects.json", out)
    return out


@pytest.fixture
def jam_project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "Movies").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(music, "get_key", lambda: None)
    video, song = make_jam(home / "Movies")
    lib = Library(home / "Movies" / "obCINE Projects")
    p = lib.create({"title": "Back yard", "mode": "jam", "target_length_s": 15, "parts": 3,
                    "formats": ["9:16"], "footage": [str(video)]})
    lib._run(p)
    return lib, p, song


def test_jam_finds_the_best_parts_and_plays_its_own_sound(jam_project, tmp_path):
    lib, p, song = jam_project
    job = p.read_json(p.work / "job.json")
    assert job["status"] == "done", job
    d = jam.load(p)
    assert 1 <= len(d["parts"]) <= 3
    best = min(d["parts"], key=lambda x: x["rank"])
    assert best["s"] >= 31 and 13 <= best["e"] - best["s"] <= 17.5  # in the loud half, on the bar
    assert all(abs((x["e"] - x["s"]) - 15) < 2.5 for x in d["parts"])
    rc = p.read_json(p.roughcut_path)
    assert rc["jam"] == best["id"] and rc["clips"][0]["kind"] == "jam"
    assert not (p.work / "transcripts").exists() or not list((p.work / "transcripts").glob("*.json"))
    edl = render.edit_list(p, rc)
    plan = music.plan_audio(p, edl, rc, music.load_sound(p), voice_ok=False)
    assert [x["mode"] for x in plan] == ["original"]
    # the export's sound is the recording itself, unbroken
    st = {"captions": False, "titles": False, "logo": False, "end_card": False, "grade_used": "natural", "kit_data": None}
    out = jam.export_parts(p, st, {"resolution": "720", "quality": "standard", "aspect": "9:16", "captions": False},
                           ids=[best["id"]], log=lambda *_: None)
    f = out[0]["path"]
    assert "part 1" in out[0]["file"]
    pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height:format=duration",
                                    "-of", "json", f], capture_output=True, text=True).stdout)
    assert pr["streams"][0]["width"] == 720 and pr["streams"][0]["height"] == 1280
    assert abs(float(pr["format"]["duration"]) - (best["e"] - best["s"])) < 0.2
    sr = 22050
    a = music.load_audio(f, sr)
    s = music.load_audio(song, sr)[int(best["s"] * sr):][: len(a)]
    n = min(len(a), len(s)) - int(1.5 * sr)  # before the fade-out
    x, y = a[int(0.3 * sr):n], s[int(0.3 * sr):n]
    lag = max(range(-600, 601, 6), key=lambda k: float(np.dot(x[1000:-1000], np.roll(y, k)[1000:-1000])))
    assert np.corrcoef(x[1000:-1000], np.roll(y, lag)[1000:-1000])[0, 1] > 0.9
    # the open edit is put back after exporting
    assert p.read_json(p.roughcut_path)["jam"] == best["id"]
    assert jam.load(p)["parts"][[x["id"] for x in d["parts"]].index(best["id"])]["exported"]


def test_players_are_grouped_by_where_they_stand(jam_project):
    lib, p, _ = jam_project
    mid = p.read_json(p.media_index_path)[0]["id"]
    sub = fake_players(p, mid)
    names = [(s["name"], round(s["x"], 2)) for s in sub["players"]]
    assert names == [("Left", 0.3), ("Right", 0.7)]


def test_framing_follows_cuts_or_pans_between_players(jam_project):
    lib, p, _ = jam_project
    mid = p.read_json(p.media_index_path)[0]["id"]
    fake_players(p, mid)
    m = next(m for m in p.read_json(p.media_index_path) if m["id"] == mid)
    crop_w = (9 / 16) / (16 / 9)
    part = min(jam.load(p)["parts"], key=lambda x: x["rank"])
    t0, t1 = part["s"], part["e"]
    # one player: the crop stays on them
    k = jam.frame_keys(p, m, t0, t1, crop_w, {"camera": "follow", "subjects": ["s2"]})["keys"]
    assert all(abs(x - 0.7) < 0.05 for _, x in k)
    # both, too far apart to fit: auto cuts between them on the bar (every 2 bars = 4 s at 120 BPM)
    k = jam.frame_keys(p, m, t0, t1, crop_w, {"camera": "auto", "subjects": ["s1", "s2"], "every": 2})["keys"]
    xs = [round(x, 2) for _, x in k]
    assert min(xs) < 0.35 and max(xs) > 0.65
    jumps = [(a, b) for a, b in zip(k, k[1:]) if abs(b[1] - a[1]) > 0.2]
    assert jumps and all(b[0] - a[0] < 0.01 for a, b in jumps)  # cuts, not pans
    beats = jam.listen(p, m)["beats"]
    for a, b in jumps:
        assert min(abs(b[0] - t) for t in beats) < 0.02  # on a beat
    # pan: the same moves, eased over time
    k = jam.frame_keys(p, m, t0, t1, crop_w, {"camera": "pan", "subjects": ["s1", "s2"], "every": 2})["keys"]
    moves = [(a, b) for a, b in zip(k, k[1:]) if abs(b[1] - a[1]) > 0.2]
    assert moves and all(b[0] - a[0] > 0.3 for a, b in moves)
    assert jam.frame_keys(p, m, t0, t1, crop_w, {"camera": "wide"})["wide"]


def test_framing_reaches_the_render_and_editor(jam_project):
    lib, p, _ = jam_project
    mid = p.read_json(p.media_index_path)[0]["id"]
    fake_players(p, mid)
    part = min(jam.load(p)["parts"], key=lambda x: x["rank"])
    jam.update_part(p, part["id"], {"frame": {"camera": "wide"}})
    fr = analyze.framing(p, render.edit_list(p, p.read_json(p.roughcut_path)), "9:16")
    assert fr[0]["wide"]
    st = {"captions": False, "titles": False, "logo": False, "end_card": False, "grade_used": "natural", "kit_data": None}
    out = jam.export_parts(p, st, {"resolution": "720", "quality": "standard", "aspect": "9:16", "captions": False},
                           ids=[part["id"]], log=lambda *_: None)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                            out[0]["path"]], capture_output=True, text=True).stdout
    assert probe.splitlines()[0] == "720,1280"
    jam.update_part(p, part["id"], {"frame": {"camera": "cut", "subjects": ["s1", "s2"]}})
    fr = analyze.framing(p, render.edit_list(p, p.read_json(p.roughcut_path)), "9:16")
    assert not fr[0].get("wide") and len(fr[0]["keys"]) > 2
    # trims made in the editor go back to the part
    rc = p.read_json(p.roughcut_path)
    rc["clips"][0]["pieces"] = [[part["s"] + 1, part["e"]]]
    jam.sync_from_cut(p, rc)
    assert next(x for x in jam.load(p)["parts"] if x["id"] == part["id"])["s"] == round(part["s"] + 1, 3)
    # your own part at the playhead
    np_ = jam.add_part(p, mid, 5.2, 15)
    assert np_["custom"] and abs(np_["e"] - np_["s"] - 15) < 1


def test_edits_inside_a_part_survive_and_parts_stay_consistent(jam_project):
    lib, p, _ = jam_project
    mid = p.read_json(p.media_index_path)[0]["id"]
    d = jam.load(p)
    part = next(x for x in d["parts"] if x["id"] == d["open"])
    # cut 2 s out of the middle in the editor: the export plays the same two pieces
    rc = p.read_json(p.roughcut_path)
    a, b = part["s"], part["e"]
    rc["clips"][0]["pieces"] = [[a, a + 5], [a + 7, b]]
    jam.sync_from_cut(p, rc)
    cut = jam.part_cut(p, next(x for x in jam.load(p)["parts"] if x["id"] == part["id"]))
    assert cut["clips"][0]["pieces"] == [[a, round(a + 5, 3)], [round(a + 7, 3), b]]
    # removing the open part opens another one
    jam.remove_part(p, part["id"])
    d = jam.load(p)
    assert d["open"] in [x["id"] for x in d["parts"]]
    assert p.read_json(p.roughcut_path)["jam"] == d["open"]
    # no part in the last second of the recording
    dur = p.read_json(p.media_index_path)[0]["duration"]
    np_ = jam.add_part(p, mid, dur, 15)
    assert np_["e"] - np_["s"] >= 1 and np_["e"] <= dur + 0.01
