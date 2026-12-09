"""Music & sound: Epidemic Sound MCP client (against a local fake), beat grid,
snapping cuts to the beat, the soundtrack mix and an export with music."""
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from studio import music, render, styles

from .test_pipeline import HAVE_FF, dur, footage, project  # noqa: F401

pytestmark = pytest.mark.skipif(not HAVE_FF, reason="needs ffmpeg + espeak-ng")


def make_beat_track(path: Path, bpm: float = 100, seconds: float = 40, sr: int = 44100, offset: float = 0.23):
    """Click track: a pad plus a kick on every beat starting at `offset`."""
    t = np.arange(int(sr * seconds)) / sr
    y = 0.05 * np.sin(2 * np.pi * 220 * t)
    period = 60 / bpm
    for b in np.arange(offset, seconds, period):
        i = int(b * sr)
        n = min(len(y) - i, int(0.08 * sr))
        y[i:i + n] += 0.8 * np.exp(-np.arange(n) / (0.012 * sr)) * np.sin(2 * np.pi * 60 * np.arange(n) / sr)
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "-",
                    str(path)], input=pcm, check=True)
    return path


@pytest.fixture
def fake_epidemic(tmp_path):
    track = make_beat_track(tmp_path / "track.wav")
    calls = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):  # asset downloads
            data = track.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            assert self.headers["Authorization"] == "Bearer good-key" or self._deny()
            msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(msg)
            if "id" not in msg:
                self.send_response(202)
                self.end_headers()
                return
            base = f"http://127.0.0.1:{self.server.server_address[1]}"
            if msg["method"] == "initialize":
                result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
            else:
                name, args = msg["params"]["name"], msg["params"]["arguments"]
                data = {
                    "SearchRecordings": {"data": {"recordings": {"nodes": [{"recording": {
                        "id": "11111111-1111-1111-1111-111111111111", "title": "Sunrise", "bpm": 100,
                        "coverArtUrl": "", "audioFile": {"durationInMilliseconds": 200000, "lqmp3Url": base + "/p.mp3"},
                        "credits": [{"role": "MAIN_ARTIST", "artist": {"name": "Victor"}}],
                        "tags": [{"displayName": "warm"}]}}]}}},
                    "SearchSoundEffects": {"data": {"soundEffects": {"nodes": [{"soundEffect": {
                        "id": "22222222-2222-2222-2222-222222222222", "title": "Whoosh",
                        "audioFile": {"durationInMilliseconds": 1200, "lqmp3Url": base + "/w.mp3"}, "tags": []}}]}}},
                    "EditRecording": {"data": {"recordingEdit": {"id": "job-1", "status": "PENDING"}}},
                    "PollEditRecordingJob": {"data": {"recordingEditJob": {"id": "job-1", "status": "COMPLETED",
                                                                           "edit": {"id": "edit-1", "durationMs": 1}}}},
                    "DownloadRecordingEdit": {"data": {"recordingEditDownload": {"assetUrl": base + "/edit.wav"}}},
                    "DownloadRecording": {"data": {"recordingDownload": {"assetUrl": base + "/full.wav"}}},
                    "DownloadSoundEffect": {"data": {"soundEffectDownload": {"assetUrl": base + "/fx.wav"}}},
                }[name]
                result = {"content": [{"type": "text", "text": json.dumps(data)}]}
                calls.append({"tool": name, "args": args})
            body = f"event: message\ndata: {json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': result})}\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Mcp-Session-Id", "s-1")
            self.end_headers()
            self.wfile.write(body.encode())

        def _deny(self):
            self.send_response(401)
            self.end_headers()
            raise ConnectionAbortedError

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/mcp"
    yield url, calls
    srv.shutdown()


def test_key_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_CONFIG", str(tmp_path / "cfg"))
    monkeypatch.delenv("STUDIO_EPIDEMIC_KEY", raising=False)
    assert music.get_key() is None
    music.set_key(" abc ")
    assert music.get_key() == "abc"
    assert oct((tmp_path / "cfg" / "epidemic_key").stat().st_mode)[-3:] == "600"
    music.clear_key()
    assert music.get_key() is None


def test_client_search_and_fit(fake_epidemic, tmp_path):
    url, calls = fake_epidemic
    with pytest.raises(music.MusicError):
        music.search_music(music.Epidemic(key="bad", endpoint=url), "x")
    c = music.Epidemic(key="good-key", endpoint=url)
    res = music.search_music(c, "warm documentary")
    assert res[0]["title"] == "Sunrise" and res[0]["artist"] == "Victor" and res[0]["duration"] == 200
    fx = music.search_sfx(c, "whoosh")
    assert fx[0]["title"] == "Whoosh"
    t = music.fetch_track(c, res[0], tmp_path / "m", target_s=60)
    assert t["fitted"] and (tmp_path / "m" / t["file"]).stat().st_size > 1000
    edit = next(x for x in calls if x.get("tool") == "EditRecording")
    assert edit["args"]["input"]["targetDurationMs"] == 60000
    f = music.fetch_sfx(c, fx[0], tmp_path / "m")
    assert (tmp_path / "m" / f["file"]).exists()


def test_beat_grid(tmp_path):
    p = make_beat_track(tmp_path / "b.wav", bpm=100, offset=0.23)
    bt = music.beat_times(p, 100)
    assert bt["bpm"] == 100
    assert abs(((bt["beats"][3] - 0.23) % 0.6 + 0.3) % 0.6 - 0.3) < 0.03  # on the clicks
    est = music.beat_times(p)  # tempo estimated without the catalogue's bpm
    assert abs(est["bpm"] - 100) < 4 or abs(est["bpm"] - 200) < 8 or abs(est["bpm"] - 50) < 3


def test_music_query():
    q = music.music_query({"creative_direction": "Warm, authentic story of craftsmanship"},
                          {"voice": {"tone": "confident and friendly"}})
    assert "warm" in q and "authentic" in q and "confident" in q


def test_snap_to_beats(project):
    rc = project.read_json(project.roughcut_path)
    media = {m["id"]: m for m in project.read_json(project.media_index_path, [])}
    edl = render.edit_list(project, rc)
    cuts = [p["rec_out"] for p in edl[:-1]]
    beats = [round(c + 0.15, 3) for c in cuts]  # every cut is 0.15 s early
    moved = music.snap_to_beats(rc, media, beats + [999])
    edl2 = render.edit_list(project, rc)
    assert moved >= 1
    hits = sum(any(abs(p["rec_out"] - b) < 0.02 for b in beats) for p in edl2[:-1])
    assert hits >= 1
    # no piece now ends inside a word it didn't include before
    for c in rc["clips"]:
        for a, b in c["pieces"]:
            for w in c["words"]:
                assert not (w["s"] < b - 0.03 < w["e"] and (w["s"] + w["e"]) / 2 > b)


def test_mix_and_export_with_music(project, tmp_path):
    rc = project.read_json(project.roughcut_path)
    mdir = music.music_dir(project)
    mdir.mkdir(parents=True, exist_ok=True)
    make_beat_track(mdir / "t.wav", seconds=60)
    make_beat_track(mdir / "fx.wav", seconds=1)
    first = next(c for c in rc["clips"] if c["enabled"])
    music.save_sound(project, {"track": {"id": "t", "title": "T", "file": "t.wav"},
                               "clip_audio": {first["id"]: "mute"},
                               "sfx": [{"file": "fx.wav", "at": 1.0, "db": -6}], "transitions": "dip"})
    edl = render.edit_list(project, rc)
    plan = music.plan_audio(project, edl, rc, music.load_sound(project), voice_ok=False)
    assert plan[0]["mode"] == "mute"
    out = music.build_mix(project, edl, rc, music.load_sound(project), tmp_path / "mix.wav", final=False)
    assert dur(out) == pytest.approx(edl[-1]["rec_out"], abs=0.15)
    vol = subprocess.run(["ffmpeg", "-v", "info", "-t", "0.8", "-i", str(out), "-af", "volumedetect", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    assert "mean_volume" in vol and "-inf" not in vol.split("mean_volume")[1][:12]  # music under the muted clip
    st = styles.project_style(project, styles.Kits(tmp_path / "lib"))
    vid = render.render_final(project, dict(st, end_card=False), {"resolution": "720", "quality": "standard"},
                              log=lambda *_: None)
    assert dur(vid) == pytest.approx(edl[-1]["rec_out"], abs=0.6)


def test_mute_all_eq_and_colour_export(project, tmp_path):
    rc = project.read_json(project.roughcut_path)
    mdir = music.music_dir(project)
    mdir.mkdir(parents=True, exist_ok=True)
    make_beat_track(mdir / "t.wav", seconds=60)
    mix = {"voice": {"preset": "clarity", "eq": {**music.EQ_FLAT, **music.EQ_PRESETS["voice"]["clarity"][1]}},
           "music": {"db": -3, "eq": {**music.EQ_FLAT, "low": 3}}, "master": {"loudness": "-14"}}
    music.save_sound(project, {"track": {"id": "t", "title": "T", "file": "t.wav"}, "default_audio": "mute",
                               "mix": mix, "clip_audio": {}, "sfx": []})
    edl = render.edit_list(project, rc)
    plan = music.plan_audio(project, edl, rc, music.load_sound(project), voice_ok=False)
    assert {p["mode"] for p in plan} == {"mute"}
    out = music.build_mix(project, edl, rc, music.load_sound(project), tmp_path / "mix.wav", final=True)
    assert dur(out) == pytest.approx(edl[-1]["rec_out"], abs=0.2)
    styles.save_style(project, {"color": {"exposure": 0.5, "temperature": 0.5, "saturation": 1.2,
                                          "lift": {"x": 0.2, "y": 0, "l": 0}}})
    st = styles.project_style(project, styles.Kits(tmp_path / "lib"))
    vid = render.render_final(project, dict(st, end_card=False), {"resolution": "720", "quality": "standard"},
                              log=lambda *_: None)
    assert dur(vid) == pytest.approx(edl[-1]["rec_out"], abs=0.6)
