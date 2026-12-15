"""Hand-off to Final Cut: exact frame rates, muted clip sound, the song on its own
lane, links to the real files, and finding footage again after it moved."""
import json
import subprocess
import threading
import urllib.request
import xml.dom.minidom
from fractions import Fraction
from pathlib import Path

import pytest

from studio import ingest, music, relink, render
from studio.project import Project

from .test_music import make_beat_track


def ffprobe(path):
    out = json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
                                     "-show_format", str(path)], capture_output=True, text=True, check=True).stdout)
    v = next(s for s in out["streams"] if s["codec_type"] == "video")
    return {"w": v["width"], "h": v["height"], "rate": Fraction(v["r_frame_rate"]),
            "dur": float(out["format"]["duration"])}


def clip(path, rate, size="320x180", secs=6):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d={secs}",
                    "-f", "lavfi", "-i", f"sine=f=440:d={secs}", "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac", "-shortest", str(path)], check=True)


@pytest.fixture
def proj(tmp_path):
    """Footage outside the project (on 'a drive'), linked in the way the app does it."""
    drive = tmp_path / "drive"
    drive.mkdir()
    clip(drive / "a.mov", "24000/1001")
    clip(drive / "b.mov", "30000/1001", size="640x360")
    p = Project.init(tmp_path / "proj")
    raw = p.dir("raw")
    for n in ("a", "b"):
        (raw / f"{n}.mov").symlink_to(drive / f"{n}.mov")
    media = []
    for n in ("a", "b"):
        info = ingest.probe(raw / f"{n}.mov")
        media.append({"id": n, "path": f"raw/{n}.mov", "kind": "video", **info})
    p.write_json(p.media_index_path, media)
    clips = [{"id": "c1", "media": "a", "enabled": True, "start": 0.5, "end": 3.0, "pieces": [[0.5, 3.0]], "kind": "talk"},
             {"id": "c2", "media": "b", "enabled": True, "start": 1.0, "end": 4.2, "pieces": [[1.0, 4.2]], "kind": "beat"},
             {"id": "c3", "media": "a", "enabled": True, "start": 3.0, "end": 5.5, "pieces": [[3.0, 5.5]], "kind": "talk"}]
    p.write_json(p.roughcut_path, {"clips": clips, "questions": []})
    mdir = music.music_dir(p)
    mdir.mkdir(parents=True, exist_ok=True)
    make_beat_track(mdir / "song.wav", bpm=120, seconds=20, offset=0.0)
    music.save_sound(p, {"track": {"id": "s", "title": "Song", "file": "song.wav", "bpm": 120, "duration": 20},
                         "beats": music.beat_times(mdir / "song.wav", 120)["beats"],
                         "clip_audio": {"c1": "original", "c2": "mute", "c3": "original"}, "music_start": 0.0, "music_offset": 2.0})
    return p, drive


def parse_time(s):
    return Fraction(s[:-1]) if s.endswith("s") else Fraction(s)


def test_fcpxml_matches_the_source_files(proj):
    p, drive = proj
    doc = xml.dom.minidom.parse(str(render.export_fcpxml(p)))
    formats = {f.getAttribute("id"): f for f in doc.getElementsByTagName("format")}
    assets = {a.getAttribute("id"): a for a in doc.getElementsByTagName("asset")}
    # every video asset carries its own size and exact rate, read back with ffprobe
    for a in assets.values():
        if a.getAttribute("hasVideo") != "1":
            continue
        src = Path(a.getElementsByTagName("media-rep")[0].getAttribute("src")[len("file://"):])
        assert src.parent == drive.resolve()  # the real file, not the project's link
        fp = ffprobe(src)
        f = formats[a.getAttribute("format")]
        assert (int(f.getAttribute("width")), int(f.getAttribute("height"))) == (fp["w"], fp["h"])
        assert 1 / parse_time(f.getAttribute("frameDuration")) == fp["rate"]
    seq = doc.getElementsByTagName("sequence")[0]
    seq_rate = 1 / parse_time(formats[seq.getAttribute("format")].getAttribute("frameDuration"))
    assert seq_rate == Fraction(24000, 1001)
    spine = doc.getElementsByTagName("spine")[0]
    top = [c for c in spine.childNodes if getattr(c, "tagName", "") == "asset-clip"]
    edl = render.edit_list(p)
    assert len(top) == len(edl)
    for c, piece in zip(top, edl):
        off, ln = parse_time(c.getAttribute("offset")), parse_time(c.getAttribute("duration"))
        # on a frame of the sequence, and within one frame of obCINE's timeline
        assert (off * seq_rate).denominator == 1 and (ln * seq_rate).denominator == 1
        assert abs(float(off) - piece["rec_in"]) <= 1 / float(seq_rate)
        assert abs(float(ln) - (piece["out"] - piece["in"])) <= 1 / float(seq_rate)
        fmt = formats[c.getAttribute("format")]
        assert fmt is formats[assets[c.getAttribute("ref")].getAttribute("format")]
    muted = [bool(c.getElementsByTagName("adjust-volume")) for c in top]
    assert muted == [False, True, False]  # c2 is muted in obCINE
    music_clips = [c for c in doc.getElementsByTagName("asset-clip") if c.getAttribute("lane") == "-1"]
    assert len(music_clips) == 1
    mc = music_clips[0]
    assert assets[mc.getAttribute("ref")].getAttribute("hasVideo") == "0"
    assert float(parse_time(mc.getAttribute("start"))) == pytest.approx(2.0, abs=0.05)
    assert float(parse_time(mc.getAttribute("duration"))) == pytest.approx(edl[-1]["rec_out"], abs=0.05)


def test_find_footage_after_it_moves(proj, tmp_path):
    p, drive = proj
    assert relink.missing(p) == []
    moved = tmp_path / "new drive" / "shoot"
    moved.parent.mkdir()
    drive.rename(moved)
    assert {m["id"] for m in relink.missing(p)} == {"a", "b"}
    # a decoy with the same name but a different length is not taken
    decoy = tmp_path / "other"
    decoy.mkdir()
    clip(decoy / "a.mov", "25", secs=2)
    r = relink.relink(p, decoy)
    assert r == {"found": 0, "missing": ["a.mov", "b.mov"]}
    r = relink.relink(p, tmp_path / "new drive")
    assert r == {"found": 2, "missing": []}
    assert relink.missing(p) == []
    assert (p.root / "raw/a.mov").resolve() == (moved / "a.mov").resolve()
    assert (moved / "a.mov").is_file() and not (moved / "a.mov").is_symlink()  # originals untouched
    # reopening finds the same edit, and the export points at the new place
    again = Project.open(p.root)
    assert render.edit_list(again) == render.edit_list(p)
    doc = xml.dom.minidom.parse(str(render.export_fcpxml(again)))
    srcs = [r.getAttribute("src") for r in doc.getElementsByTagName("media-rep")]
    assert any("new%20drive" in s for s in srcs)


def test_find_footage_button_route(proj, tmp_path, monkeypatch):
    p, drive = proj
    from studio import app
    monkeypatch.setattr(app, "allowed_path", lambda _p: True)  # the test folders are outside the home folder
    lib = app.Library(p.root.parent)
    moved = tmp_path / "moved"
    drive.rename(moved)
    card = next(c for c in lib.list() if c["slug"] == p.root.name)
    assert card["missing"] == 2
    httpd = app.serve_app(lib, port=0, open_browser=False)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/api/projects/{p.root.name}/find-footage"
    req = urllib.request.Request(url, data=json.dumps({"folder": str(moved)}).encode(), method="POST")
    got = json.loads(urllib.request.urlopen(req).read())
    httpd.shutdown()
    assert got == {"found": 2, "missing": []}
    assert next(c for c in lib.list() if c["slug"] == p.root.name)["missing"] == 0
