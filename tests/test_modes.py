"""Kinds of video: music video (own song, never interrupted), no talking (with
or without music) and presentations (slides to narrate over)."""
import json
import subprocess
import threading
import time
import urllib.request

import numpy as np
import pytest

from studio import modes, music, render
from studio.app import Library, serve_app
from studio.project import Project

from .test_music import make_beat_track
from .test_pipeline import HAVE_FF

pytestmark = pytest.mark.skipif(not HAVE_FF, reason="needs ffmpeg + espeak-ng")


def make_song(path, seconds=60, loud=(24, 48)):
    """120 BPM click track, quiet except one loud stretch (the "chorus")."""
    tmp = path.with_suffix(".tmp.wav")
    make_beat_track(tmp, bpm=120, seconds=seconds, offset=0.0)
    a, b = loud
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp), "-af",
                    f"volume='if(between(t,{a},{b}),1,0.12)':eval=frame", str(path)], check=True)
    tmp.unlink()
    return path


def make_clips(d, n=2):
    out = []
    for k in range(n):
        f = d / f"shot{k}.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error",
                        "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=5",
                        "-f", "lavfi", "-i", "smptebars=s=320x180:r=25:d=5",
                        "-f", "lavfi", "-i", "mandelbrot=s=320x180:r=25",
                        "-f", "lavfi", "-i", f"sine=f={330 + 110 * k}:d=15",
                        "-filter_complex", "[2:v]trim=0:5,setpts=PTS-STARTPTS[m];[0:v][1:v][m]concat=n=3:v=1:a=0[v]",
                        "-map", "[v]", "-map", "3:a", "-t", "15",
                        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(f)], check=True)
        out.append(f)
    return out


@pytest.fixture
def app(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "Movies").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(music, "get_key", lambda: None)
    lib = Library(home / "Movies" / "obCINE Projects")
    httpd = serve_app(lib, port=0, open_browser=False)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(p, b, raw=False):
        data = b if raw else json.dumps(b).encode()
        req = urllib.request.Request(base + p.replace(" ", "%20"), data=data,
                                     headers={"Content-Type": "application/octet-stream" if raw else "application/json"})
        return json.loads(urllib.request.urlopen(req).read())

    def get(p):
        return json.loads(urllib.request.urlopen(base + p.replace(" ", "%20")).read())

    def wait(slug):
        for _ in range(600):
            j = get(f"/api/projects/{slug}/job")
            if j["status"] != "running":
                return j
            time.sleep(0.25)
        raise AssertionError("pipeline did not finish")

    yield home, lib, post, get, wait
    httpd.shutdown()


def test_music_video_plays_the_song_uninterrupted_from_its_best_part(app):
    home, lib, post, get, wait = app
    clips = make_clips(home / "Movies")
    song = make_song(home / "Movies" / "My Song.wav")
    slug = post("/api/projects", {"title": "Teaser", "mode": "music_video", "music_source": "own",
                                  "song": str(song), "target_length_s": 20, "formats": ["9:16"],
                                  "footage": [str(c) for c in clips]})["slug"]
    job = wait(slug)
    assert job["status"] == "done", job
    p = Project.open(lib.root / slug)
    assert p.brief["mode"] == "music_video" and p.brief["music_source"] == "own"
    assert not list((p.work / "transcripts").glob("*.json")) if (p.work / "transcripts").exists() else True
    snd = music.load_sound(p)
    assert snd["track"]["own"] and snd["track"]["title"] == "My Song"
    assert abs(snd["track"]["bpm"] - 120) < 2
    # starts in the loud stretch, on a beat, with the whole cut inside it
    assert 23.5 <= snd["music_offset"] <= 28.5
    rc = p.read_json(p.roughcut_path)
    assert rc["beat_edit"] and all(c["kind"] == "beat" for c in rc["clips"])
    edl = render.edit_list(p, rc)
    total = edl[-1]["rec_out"]
    assert 16 <= total <= 23
    # the song is one unbroken span under the whole edit, and every clip is muted
    start, off, length = music.music_span(snd, total, snd["track"]["duration"])
    assert start == 0 and abs(length - total) < 0.01 and off == snd["music_offset"]
    plan = music.plan_audio(p, edl, rc, snd, voice_ok=False)
    assert {x["mode"] for x in plan} == {"mute"}
    # the library card says what kind of video it is
    assert get("/api/library")["projects"][0]["mode"] == "music_video"
    # take the music out, then re-make: a steady pace with the clips' own sound
    st = post(f"/p/{slug}/api/sound/remove", {})
    assert st["sound"]["track"] is None and st["mode"] == "music_video"
    j = post(f"/p/{slug}/api/sound/beatcut", {"shot_beats": 4})
    for _ in range(200):
        r = get(f"/p/{slug}/api/job/{j['job']}")
        if r["status"] != "running":
            break
        time.sleep(0.2)
    assert r["status"] == "done", r
    snd = music.load_sound(p)
    assert snd["default_audio"] == "original" and not snd["music"]
    plan = music.plan_audio(p, render.edit_list(p, r["roughcut"]), r["roughcut"], snd, voice_ok=False)
    assert {x["mode"] for x in plan} == {"original"}
    # and put a song back by uploading it from the Sound panel
    j = post(f"/p/{slug}/api/capture/song?name=Other.wav", song.read_bytes(), raw=True)
    for _ in range(200):
        r = get(f"/p/{slug}/api/job/{j['job']}")
        if r["status"] != "running":
            break
        time.sleep(0.2)
    assert r["status"] == "done" and r["track"]["title"] == "Other"
    assert music.load_sound(p)["music"] is True


def test_no_talking_without_music_keeps_natural_sound(app):
    home, lib, post, get, wait = app
    clips = make_clips(home / "Movies")
    slug = post("/api/projects", {"title": "Process", "mode": "broll", "music_source": "none",
                                  "target_length_s": 15, "footage": [str(c) for c in clips]})["slug"]
    job = wait(slug)
    assert job["status"] == "done", job
    p = Project.open(lib.root / slug)
    snd = music.load_sound(p)
    assert snd["track"] is None and snd["default_audio"] == "original"
    rc = p.read_json(p.roughcut_path)
    edl = render.edit_list(p, rc)
    assert 12 <= edl[-1]["rec_out"] <= 18 and len(rc["clips"]) >= 4
    lens = [c["end"] - c["start"] for c in rc["clips"]]
    assert max(lens) - min(lens) < 2.5  # an even pace


def test_epidemic_choice_needs_no_key_to_create(app):
    home, lib, post, get, wait = app
    clips = make_clips(home / "Movies", 1)
    slug = post("/api/projects", {"title": "B", "mode": "broll", "music_source": "epidemic",
                                  "target_length_s": 15, "footage": [str(c) for c in clips]})["slug"]
    assert wait(slug)["status"] == "done"  # no key: falls back to a cut without music


def test_own_song_is_required_for_music_video(app):
    home, lib, post, get, wait = app
    clips = make_clips(home / "Movies", 1)
    with pytest.raises(urllib.error.HTTPError):
        post("/api/projects", {"title": "x", "mode": "music_video", "music_source": "own",
                               "footage": [str(clips[0])]})


def make_pdf(path, n=3):
    from PIL import Image, ImageDraw
    pages = []
    for k in range(n):
        im = Image.new("RGB", (1280, 720), (30 + 60 * k, 40, 90))
        ImageDraw.Draw(im).rectangle([100, 100, 500 + 100 * k, 300], fill=(240, 240, 240))
        pages.append(im)
    pages[0].save(path, save_all=True, append_images=pages[1:])
    return path


def test_presentation_slides_become_stills_for_the_record_studio(app):
    pytest.importorskip("PIL")
    if not (modes.shutil.which("pdftoppm") or modes._helper()):
        pytest.skip("no PDF renderer")
    home, lib, post, get, wait = app
    deck = make_pdf(home / "Movies" / "Pitch deck.pdf")
    slug = post("/api/projects", {"title": "Pitch", "mode": "presentation", "slides": [str(deck)]})["slug"]
    job = wait(slug)
    assert job["status"] == "done" and job["slides"] == 3, job
    cap = get(f"/p/{slug}/api/capture")
    assert cap["mode"] == "presentation"
    names = [s["name"] for s in cap["stills"]]
    assert names == ["Pitch deck 01.png", "Pitch deck 02.png", "Pitch deck 03.png"]
    w = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width", "-of", "csv=p=0",
                        str(lib.root / slug / "references" / "stills" / names[0])], capture_output=True, text=True)
    assert int(w.stdout.strip()) >= 1280
    card = get("/api/library")["projects"][0]
    assert card["mode"] == "presentation" and card["job"]["stage"] == "record"
    # a deck added later from the studio is appended
    j = post(f"/p/{slug}/api/capture/slides?name=More.pdf", make_pdf(home / "m.pdf", 2).read_bytes(), raw=True)
    for _ in range(100):
        r = get(f"/p/{slug}/api/job/{j['job']}")
        if r["status"] != "running":
            break
        time.sleep(0.2)
    assert r["status"] == "done" and r["added"] == 2 and len(r["stills"]) == 5


def test_best_start_prefers_the_loud_part(tmp_path):
    p = Project.init(tmp_path / "p")
    song = make_song(tmp_path / "s.wav", seconds=60, loud=(30, 50))
    modes.use_own_song(p, song)
    snd = music.load_sound(p)
    t = modes.best_start(p, snd, 16)
    assert 29 <= t <= 34
    # a song shorter than the cut plays from the top
    assert modes.best_start(p, snd, 70) == 0.0
    assert np.isclose(modes.no_music_grid(3, 120)[1], 0.5)
