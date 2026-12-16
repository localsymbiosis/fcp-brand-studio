"""Local review server: serves the browser rough-cut player, streams proxies
with HTTP range support, and saves edits / notes / approval to the project."""
from __future__ import annotations

import json
import mimetypes
import re
import shutil
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import capture
from . import render
from . import styles as st_mod
from .parse import summarize
from .project import Project

PLAYER_DIR = Path(__file__).parent / "player"
CAPTURE_LOCK = threading.Lock()  # one recording/slideshow is added to the cut at a time


def validate_roughcut(rc: dict) -> None:
    if not isinstance(rc, dict) or not isinstance(rc.get("clips"), list):
        raise ValueError("roughcut must have a clips list")
    for c in rc["clips"]:
        for k in ("id", "media", "pieces", "enabled"):
            if k not in c:
                raise ValueError(f"clip missing {k}")
        for p in c["pieces"]:
            if len(p) != 2 or not (0 <= float(p[0]) < float(p[1])):
                raise ValueError(f"bad piece {p} in {c['id']}")


def peaks(p: Project, mid: str, rate: int = 100) -> dict:
    """Waveform peaks (0-255, `rate` per second) for the timeline, cached."""
    cache = p.work / "peaks" / f"{mid}.json"
    if cache.exists():
        return p.read_json(cache)
    import numpy as np
    from .ingest import load_wav
    m = next((m for m in p.read_json(p.media_index_path, []) if m["id"] == mid), None)
    if not m or not m.get("wav"):
        return {"rate": rate, "data": []}
    x = load_wav(p.root / m["wav"])
    hop = 16000 // rate
    n = len(x) // hop
    pk = np.abs(x[: n * hop]).reshape(n, hop).max(axis=1)
    pk = np.sqrt(pk / (pk.max() + 1e-9))  # perceptual-ish scaling
    out = {"rate": rate, "data": (pk * 255).astype(int).tolist()}
    p.write_json(cache, out)
    return out


def music_peaks(p: Project, rate: int = 50) -> dict:
    """Waveform of the chosen music track, for the music lane."""
    import subprocess
    import numpy as np
    from . import music
    track = music.load_sound(p).get("track") or {}
    f = music.music_dir(p) / track["file"] if track.get("file") else None
    if not f or not f.exists():
        return {"rate": rate, "data": [], "duration": 0}
    cache = music.music_dir(p) / f"{f.stem}.peaks.json"
    if cache.exists() and cache.stat().st_mtime >= f.stat().st_mtime:
        return p.read_json(cache)
    sr = rate * 160
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                       capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768
    n = len(x) // 160
    pk = np.abs(x[: n * 160]).reshape(n, 160).max(axis=1) if n else np.zeros(0)
    pk = np.sqrt(pk / (pk.max() + 1e-9)) if n else pk
    out = {"rate": rate, "data": (pk * 255).astype(int).tolist(), "duration": round(len(x) / sr, 3)}
    p.write_json(cache, out)
    return out


_THUMB_SLOTS = threading.BoundedSemaphore(2)  # at most two ffmpeg frame grabs at once (keeps fans quiet)


def thumb(p: Project, mid: str, t: float) -> Path | None:
    """Small JPEG frame for the filmstrip, cached per second of source."""
    t = max(0, int(t))
    out = p.work / "thumbs" / f"{mid}_{t}.jpg"
    if out.exists():
        return out
    m = next((m for m in p.read_json(p.media_index_path, []) if m["id"] == mid), None)
    if not m or not (m.get("proxy") or m.get("has_video")):
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    import subprocess
    with _THUMB_SLOTS:
        if out.exists():  # another request made it while this one waited
            return out
        tmp = out.with_suffix(".part.jpg")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "1", "-ss", str(t), "-i", str(p.root / (m.get("proxy") or m["path"])),
                        "-frames:v", "1", "-vf", "scale=-2:72", "-q:v", "6", str(tmp)], capture_output=True)
        if tmp.exists():
            tmp.replace(out)  # never serve a half-written frame
    return out if out.exists() else None


def run_job(jobs: dict, prefix: str, fn) -> str:
    job = f"{prefix}-{int(time.time() * 1000)}"
    jobs[job] = {"status": "running", "progress": 0}

    def work():
        try:
            jobs[job] = {"status": "done", "progress": 1, **(fn() or {})}
        except Exception as e:  # noqa: BLE001 - surfaced to the page
            jobs[job] = {"status": "error", "error": str(e)[-600:]}
    threading.Thread(target=work, daemon=True).start()
    return job


def public_style(st: dict) -> dict:
    out = {k: v for k, v in st.items() if k not in ("kit_dir",)}
    out["color"] = {**st_mod.COLOR_DEFAULT, **(st.get("color") or {})}
    if out.get("kit_data"):
        out["kit_data"] = {k: v for k, v in out["kit_data"].items() if k != "_dir"}
    return out


class Handler(BaseHTTPRequestHandler):
    project: Project
    jobs: dict = {}
    kits = None

    def log_message(self, fmt, *args):  # quiet
        pass

    # helpers ---------------------------------------------------------------
    def _json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _file(self, path: Path, cache: int = 0):
        if not path.is_file():
            return self._json({"error": "not found"}, 404)
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            elif m.group(2):
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        if cache:
            self.send_header("Cache-Control", f"max-age={cache}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    # routes ----------------------------------------------------------------
    def do_GET(self):
        self.project_get(self.project, unquote(urlparse(self.path).path))

    def do_POST(self):
        self.project_post(self.project, urlparse(self.path).path)

    def project_get(self, p: Project, path: str):
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if path in ("", "/", "/roughcut", "/edit"):
            return self._file(PLAYER_DIR / "roughcut.html")
        if path == "/export":
            return self._file(PLAYER_DIR / "export.html")
        if path == "/studio":
            return self._file(PLAYER_DIR / "studio.html")
        if path == "/api/capture":
            from . import analyze, music
            snd = music.load_sound(p)
            rc = p.read_json(p.roughcut_path) or {}
            edl = render.edit_list(p, rc) if rc.get("clips") else []
            prev = p.work / "renders" / "roughcut_preview.mp4"
            return self._json({
                "title": p.brief.get("title") or p.root.name,
                "mode": p.brief.get("mode") or "talking",
                "stills": capture.list_stills(p),
                "voiceovers": snd.get("voiceovers") or [],
                "media": [{k: m.get(k) for k in ("id", "path", "duration", "width", "height")}
                          for m in p.read_json(p.media_index_path, []) or [] if m.get("kind") == "video"],
                "clips": [{"id": c["id"], "media": c["media"], "text": (c.get("text") or "")[:80]}
                          for c in rc.get("clips", []) if c.get("enabled")],
                # a preview older than the cut is out of date: the studio makes a new one
                "preview": int(prev.stat().st_mtime) if prev.exists() and (
                    not p.roughcut_path.exists() or prev.stat().st_mtime >= p.roughcut_path.stat().st_mtime) else None,
                "cut_length": edl[-1]["rec_out"] if edl else 0,
                "cutout": bool(analyze.capabilities().get("cutout")),
            })
        if path.startswith("/stills/"):
            f = capture.stills_dir(p) / Path(path[len("/stills/"):]).name
            return self._file(f)
        if path.startswith("/vendor/mp/"):
            try:
                f = capture.vendor_file(path[len("/vendor/mp/"):])
            except OSError as e:
                return self._json({"error": f"couldn't download background removal: {e}"}, 502)
            if not f:
                return self._json({"error": "not found"}, 404)
            return self._file(f)
        if path.startswith("/player/"):
            f = (PLAYER_DIR / path[len("/player/"):]).resolve()
            if PLAYER_DIR.resolve() in f.parents:
                return self._file(f)
            return self._json({"error": "forbidden"}, 403)
        if path == "/api/project":
            media = p.read_json(p.media_index_path, [])
            rc = p.read_json(p.roughcut_path)
            return self._json({
                "title": p.brief.get("title") or p.root.name,
                "media": [{k: m.get(k) for k in ("id", "path", "kind", "duration", "fps",
                                                 "width", "height", "proxy", "synced_audio")}
                          for m in media],
                "roughcut": rc,
                "stats": summarize(rc) if rc else None,
                "notes": p.read_json(p.work / "notes.json", []),
                "state": p.read_json(p.state_path, {}),
            })
        if path.startswith("/media-full/"):  # original file, for full-quality backgrounds in the studio
            mid = path[len("/media-full/"):]
            m = next((m for m in p.read_json(p.media_index_path, []) if m["id"] == mid), None)
            if not m:
                return self._json({"error": "unknown media"}, 404)
            return self._file(p.root / m["path"])
        if path.startswith("/media/"):
            mid = path[len("/media/"):]
            m = next((m for m in p.read_json(p.media_index_path, []) if m["id"] == mid), None)
            if not m:
                return self._json({"error": "unknown media"}, 404)
            return self._file(p.root / (m.get("proxy") or m["path"]))
        if path == "/api/style":
            return self._json({"style": public_style(st_mod.project_style(p, self.kits)),
                               "grades": {k: {"label": v["label"], "css": v["css"]} for k, v in st_mod.GRADES.items()},
                               "kits": [{"id": k["id"], "name": k["name"]} for k in (self.kits.list() if self.kits else [])]})
        if path == "/api/overlays":
            rc = p.read_json(p.roughcut_path)
            if not rc:
                return self._json({"captions": [], "titles": []})
            edl = render.edit_list(p, rc)
            clips = {c["id"]: c for c in rc["clips"]}
            return self._json({"captions": st_mod.caption_lines(edl, clips),
                               "titles": st_mod.title_cards(edl, clips, rc.get("questions") or [])})
        if path.startswith("/api/thumb/"):
            from urllib.parse import parse_qs
            q = parse_qs(urlparse(self.path).query)
            f = thumb(p, path.rsplit("/", 1)[1], float((q.get("t") or ["0"])[0]))
            return self._file(f, cache=86400) if f else self._json({"error": "no frame"}, 404)
        if path.startswith("/player/") or path.startswith("/assets/"):
            sub = path.split("/player/", 1)[-1] if path.startswith("/player/") else "assets/" + path[len("/assets/"):]
            f = (PLAYER_DIR / sub).resolve()
            if PLAYER_DIR.resolve() in f.parents:
                return self._file(f)
        if path.startswith("/kits/") and self.kits:
            _, _, kid, name = path.split("/", 3)
            f = (self.kits.path(kid) / name).resolve()
            if self.kits.path(kid) in f.parents:
                return self._file(f)
        if path == "/deliverables":
            files = sorted((p.dir("deliverables")).glob("*"), key=lambda f: -f.stat().st_mtime)
            return self._json([{"name": f.name, "mb": round(f.stat().st_size / 1e6, 1)} for f in files
                               if f.suffix.lower() in (".mp4", ".mov", ".fcpxml", ".edl")])
        if path == "/api/sound":
            return self._json(sound_state(p))
        if path == "/api/looks":
            return self._json(p.read_json(p.root.parent / ".looks.json", []) or [])
        if path.startswith("/api/framing/"):
            from . import analyze
            aspect = path.rsplit("/", 1)[1].replace("x", ":")
            rc = p.read_json(p.roughcut_path)
            return self._json(analyze.framing(p, render.edit_list(p, rc), aspect) if rc else [])
        if path.startswith("/music/"):
            from . import music
            f = (music.music_dir(p) / path[len("/music/"):]).resolve()
            if music.music_dir(p).resolve() in f.parents and f.exists():
                return self._file(f)
            return self._json({"error": "not found"}, 404)
        if path == "/api/texts":
            from . import motion
            return self._json({"texts": motion.load_texts(p), "presets": motion.PRESETS,
                               "positions": motion.POSITIONS, "sizes": motion.SIZES})
        if path == "/api/jam":
            return self._json(jam_state(p))
        if path == "/api/lines":
            from . import beatcut
            return self._json({"lines": beatcut.lines(p)})
        if path == "/api/musicpeaks":
            return self._json(music_peaks(p))
        if path == "/renders/mix.wav":
            return self._file(p.work / "renders" / "mix.wav")
        if path.startswith("/api/peaks/"):
            return self._json(peaks(p, path.rsplit("/", 1)[1]))
        if path == "/renders/roughcut_preview.mp4":
            return self._file(p.work / "renders" / "roughcut_preview.mp4")
        if path.startswith("/api/job/"):
            return self._json(self.jobs.get(path.rsplit("/", 1)[1], {"status": "unknown"}))
        return self._json({"error": "not found"}, 404)

    def sound_post(self, p: Project, path: str, data: dict):
        from . import music
        if path == "/api/sound":
            return self._json({"sound": music.save_sound(p, data)})
        if path == "/api/sound/search":
            try:
                client = music.Epidemic()
                term = (data.get("term") or "").strip() or music.music_query(p.brief)
                if data.get("kind") == "sfx":
                    return self._json({"results": music.search_sfx(client, term)})
                res = music.search_music(client, term, n=10)
                music.save_sound(p, {"suggestions": res, "query": term})
                return self._json({"results": res})
            except music.MusicError as e:
                return self._json({"error": str(e)}, 400)
        if path == "/api/sound/use":
            track = data["track"]

            def fetch():
                rc = p.read_json(p.roughcut_path)
                edl = render.edit_list(p, rc)
                total = edl[-1]["rec_out"] if edl else None
                snd = music.load_sound(p)
                fit = snd.get("fit") == "fit_music"
                t = music.fetch_track(music.Epidemic(), track, music.music_dir(p),
                                      target_s=(total + 3) if (total and fit) else None)
                bt = music.beat_times(music.music_dir(p) / t["file"], t.get("bpm"))
                music.save_sound(p, {"track": t, "beats": bt["beats"], "music_offset": 0.0, "music_start": 0.0,
                                    "music_len": None, "music": True})
                from . import modes
                modes._set_brief(p, music_source="epidemic", music=True)
                moved = 0
                if not fit and rc:  # the music leads: move every cut onto its beat
                    media = {m["id"]: m for m in p.read_json(p.media_index_path, [])}
                    moved = music.snap_to_beats(rc, media, bt["beats"], 0.0, every=snd.get("snap_every") or 1)
                    p.write_json(p.roughcut_path, rc)
                return {"track": t, "moved": moved}
            return self._json({"job": run_job(self.jobs, "music", fetch)})
        if path == "/api/sound/sfx":
            sfx, at = data["sfx"], float(data.get("at", 0))

            def fetch_fx():
                f = music.fetch_sfx(music.Epidemic(), sfx, music.music_dir(p))
                snd = music.load_sound(p)
                item = {"id": f["id"], "title": f["title"], "file": f["file"], "at": round(at, 3),
                        "db": float(data.get("db", -8)), "duration": f.get("duration")}
                music.save_sound(p, {"sfx": [*snd["sfx"], item]})
                return {"sfx": item}
            return self._json({"job": run_job(self.jobs, "sfx", fetch_fx)})
        if path == "/api/sound/whoosh":
            def whoosh():
                snd = music.load_sound(p)
                upd = {"whoosh": bool(data.get("on"))}
                if upd["whoosh"] and not snd.get("whoosh_file"):
                    client = music.Epidemic()
                    res = music.search_sfx(client, "soft whoosh transition", n=3, max_ms=3000)
                    if not res:
                        raise ValueError("No whoosh found")
                    upd["whoosh_file"] = music.fetch_sfx(client, res[0], music.music_dir(p))["file"]
                music.save_sound(p, upd)
                return {"sound": music.load_sound(p)}
            return self._json({"job": run_job(self.jobs, "whoosh", whoosh)})
        if path == "/api/sound/snap":
            snd = music.load_sound(p)
            rc = p.read_json(p.roughcut_path)
            media = {m["id"]: m for m in p.read_json(p.media_index_path, [])}
            hist = p.work / "roughcut_history"
            hist.mkdir(parents=True, exist_ok=True)
            shutil.copy(p.roughcut_path, hist / f"{time.strftime('%Y%m%d-%H%M%S')}.json")
            moved = music.snap_to_beats(rc, media, snd.get("beats") or [], music.beat_offset(snd),
                                        every=int(data.get("every") or snd.get("snap_every") or 1))
            p.write_json(p.roughcut_path, rc)
            return self._json({"moved": moved, "roughcut": rc, "stats": summarize(rc)})
        if path == "/api/sound/remove":
            from . import modes
            modes.remove_music(p)
            return self._json(sound_state(p))
        if path in ("/api/sound/beatcut", "/api/sound/snap", "/api/sound/use") and p.brief.get("mode") == "jam":
            return self._json({"error": "A jam plays its own sound: change its parts in the Jam panel."}, 400)
        if path == "/api/sound/beatcut":
            from . import beatcut, modes

            def beat():
                snd = music.save_sound(p, {"shot_beats": int(data.get("shot_beats") or 0)})
                if not snd.get("track"):  # no song: an even pace over the clips' own sound
                    if modes.mode_of(p.brief) not in ("music_video", "broll"):
                        raise ValueError("Pick a song first: the beat edit follows its beat.")
                    rc = modes.build_cut(p, log=lambda *_: None)
                    return {"roughcut": rc, "stats": summarize(rc)}
                snd = music.save_sound(p, {"default_audio": "mute"})
                rc = beatcut.build(p, snd, snd["shot_beats"], log=lambda *_: None)
                return {"roughcut": rc, "stats": summarize(rc)}
            return self._json({"job": run_job(self.jobs, "beatcut", beat)})
        if path == "/api/sound/talk":
            from . import beatcut
            rc = beatcut.restore_talk(p)
            if not rc:
                return self._json({"error": "No talking edit saved"}, 400)
            return self._json({"roughcut": rc, "stats": summarize(rc)})
        if path == "/api/sound/mix":
            def mix():
                rc = p.read_json(p.roughcut_path)
                edl = render.edit_list(p, rc)
                out = p.work / "renders" / "mix.wav"
                out.parent.mkdir(parents=True, exist_ok=True)
                music.build_mix(p, edl, rc, music.load_sound(p), out, final=False, log=lambda *_: None)
                return {"url": f"renders/mix.wav?v={int(time.time())}"}
            return self._json({"job": run_job(self.jobs, "mix", mix)})
        return self._json({"error": "not found"}, 404)

    def jam_post(self, p: Project, path: str, data: dict):
        from . import jam
        if path == "/api/jam/find":
            length = float(data.get("length") or p.brief.get("target_length_s") or 30)

            def find():
                d = jam.find_parts(p, length, n=int(data.get("n") or p.brief.get("parts") or 5), log=lambda *_: None)
                return {"jam": jam_state(p), "roughcut": p.read_json(p.roughcut_path)}
            return self._json({"job": run_job(self.jobs, "jam", find)})
        if path == "/api/jam/open":
            rc = jam.open_part(p, str(data["id"]))
            return self._json({"roughcut": rc, "jam": jam_state(p)})
        if path == "/api/jam/part":
            jam.update_part(p, str(data["id"]), data)
            return self._json({"jam": jam_state(p), "roughcut": p.read_json(p.roughcut_path)})
        if path == "/api/jam/add":
            part = jam.add_part(p, str(data["media"]), float(data.get("at") or 0),
                                float(data.get("length") or jam.load(p).get("length") or 30))
            rc = jam.open_part(p, part["id"])
            return self._json({"jam": jam_state(p), "roughcut": rc})
        if path == "/api/jam/remove":
            jam.remove_part(p, str(data["id"]))
            return self._json({"jam": jam_state(p), "roughcut": p.read_json(p.roughcut_path)})
        if path == "/api/jam/export":
            style = st_mod.project_style(p, self.kits)
            job = f"jamexport-{int(time.time())}"
            self.jobs[job] = {"status": "running", "progress": 0}

            def work():
                try:
                    def prog(f):
                        self.jobs[job] = {"status": "running", "progress": round(f, 3)}
                    opts = {"resolution": "1080", "quality": "high", "captions": False,
                            "aspect": (p.brief.get("formats") or ["9:16"])[0], **(data.get("opts") or {})}
                    done = jam.export_parts(p, style, opts, ids=data.get("ids"), progress=prog, log=lambda *_: None)
                    self.jobs[job] = {"status": "done", "progress": 1, "files": done}
                except Exception as e:  # noqa: BLE001 - surfaced to the page
                    self.jobs[job] = {"status": "error", "error": str(e)[-600:]}
            threading.Thread(target=work, daemon=True).start()
            return self._json({"job": job})
        return self._json({"error": "not found"}, 404)

    def capture_post(self, p: Project, path: str):
        """Uploads from the record studio arrive as raw bytes, not JSON."""
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        n = int(self.headers.get("Content-Length") or 0)
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        ext = capture.UPLOAD_EXT.get(ctype) or Path(q.get("name") or "").suffix.lower() or ".bin"
        tmp = p.work / "uploads" / f"up{int(time.time() * 1000)}{ext}"
        try:
            if path == "/api/capture/still":
                capture.receive(self.rfile, n, tmp)
                if q.get("cutout") == "1":
                    try:
                        return self._json(capture.cutout_still(p, tmp, q.get("name") or "Selfie"))
                    except Exception as e:  # noqa: BLE001 - the page keeps its own cut-out
                        return self._json({"error": f"cut-out unavailable: {e}"}, 501)
                    finally:
                        tmp.unlink(missing_ok=True)
                return self._json(capture.add_still(p, tmp, q.get("name") or f"Still{ext}"))
            if path in ("/api/capture/take", "/api/capture/voiceover"):
                capture.receive(self.rfile, n, tmp)
                if path.endswith("voiceover"):
                    def vo():
                        return {"voiceover": capture.add_voiceover(p, tmp, float(q.get("at") or 0))}
                    return self._json({"job": run_job(self.jobs, "vo", vo)})

                def take():
                    with CAPTURE_LOCK:
                        f = capture.finish_take(p, tmp, q.get("name") or "Take")
                        clip = capture.add_to_cut(p, f, after=q.get("after") or None,
                                                  transcribe=q.get("transcribe", "1") == "1", log=lambda *_: None)
                    return {"clip": clip["id"], "file": f.name}
                return self._json({"job": run_job(self.jobs, "take", take)})
            if path == "/api/capture/song":  # your own song, from the Sound panel
                from . import modes
                if p.brief.get("mode") == "jam":
                    raise ValueError("A jam plays its own sound.")
                capture.receive(self.rfile, n, tmp)
                name = q.get("name") or f"Song{ext}"

                def song():
                    try:
                        t = modes.use_own_song(p, tmp, title=Path(name).stem)
                    finally:
                        tmp.unlink(missing_ok=True)
                    return {"track": t}
                return self._json({"job": run_job(self.jobs, "music", song)})
            if path == "/api/capture/slides":  # a PDF / Keynote / PowerPoint file, one still per slide
                from . import modes
                name = Path(q.get("name") or f"Slides{ext}").name
                tmp = tmp.with_name(capture.safe_name(Path(name).stem, "Slides") + Path(name).suffix.lower())
                capture.receive(self.rfile, n, tmp)

                def slides():
                    try:
                        got = modes.import_slides(p, tmp, log=lambda *_: None)
                    finally:
                        tmp.unlink(missing_ok=True)
                    return {"added": len(got), "stills": capture.list_stills(p)}
                return self._json({"job": run_job(self.jobs, "slides", slides)})
            data = self._body()
            if path == "/api/capture/slideshow":
                def show():
                    with CAPTURE_LOCK:
                        f = capture.slideshow(p, data.get("stills") or [], data.get("seconds", 4),
                                              bool(data.get("zoom", True)), data.get("aspect") or "16:9",
                                              data.get("title") or "Slideshow")
                        clip = capture.add_to_cut(p, f, after=data.get("after") or None, transcribe=False,
                                                  log=lambda *_: None)
                    return {"clip": clip["id"], "file": f.name}
                return self._json({"job": run_job(self.jobs, "slides", show)})
            if path == "/api/capture/voiceover/update":
                return self._json({"voiceovers": capture.update_voiceover(p, str(data["id"]), data)})
            if path == "/api/capture/still/delete":
                f = capture.stills_dir(p) / Path(str(data.get("name") or "")).name
                if f.is_file():
                    f.unlink()
                return self._json({"stills": capture.list_stills(p)})
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            tmp.unlink(missing_ok=True)
            return self._json({"error": str(e)}, 400)
        return self._json({"error": "not found"}, 404)

    def project_post(self, p: Project, path: str):
        if path.startswith("/api/capture/"):
            return self.capture_post(p, path)
        try:
            data = self._body()
            if path == "/api/roughcut":
                validate_roughcut(data)
                if p.read_json(p.roughcut_path, {}).get("approved") and not data.get("reopen"):
                    data["approved"] = False  # any edit after approval reopens review
                data.pop("reopen", None)
                hist = p.work / "roughcut_history"
                hist.mkdir(parents=True, exist_ok=True)
                if p.roughcut_path.exists():
                    shutil.copy(p.roughcut_path, hist / f"{time.strftime('%Y%m%d-%H%M%S')}.json")
                    for old in sorted(hist.glob("*.json"))[:-50]:
                        old.unlink()
                p.write_json(p.roughcut_path, data)
                if data.get("jam"):
                    from . import jam
                    jam.sync_from_cut(p, data)
                p.set_stage("rough_cut", "approved" if data.get("approved") else "awaiting_approval")
                return self._json({"ok": True, "stats": summarize(data)})
            if path == "/api/texts":
                from . import beatcut, motion, music
                snd = music.load_sound(p)
                grid = beatcut.timeline_grid(snd, 3600) if snd.get("track") and snd.get("beats") else []
                return self._json({"texts": motion.save_texts(p, data.get("texts") or [], grid)})
            if path == "/api/approve":
                rc = p.read_json(p.roughcut_path)
                rc["approved"] = True
                rc["approved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                p.write_json(p.roughcut_path, rc)
                p.set_stage("rough_cut", "approved", at=rc["approved_at"])
                return self._json({"ok": True})
            if path == "/api/notes":
                notes = p.read_json(p.work / "notes.json", [])
                note = {"id": f"n{int(time.time() * 1000)}", "t": float(data["t"]),
                        "clip": data.get("clip"), "text": str(data["text"])[:2000],
                        "stage": data.get("stage", "rough_cut"), "status": "open",
                        "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
                notes.append(note)
                p.write_json(p.work / "notes.json", notes)
                return self._json(note)
            if path == "/api/style":
                st_mod.save_style(p, data)
                return self._json({"style": public_style(st_mod.project_style(p, self.kits))})
            if path.startswith("/api/jam"):
                return self.jam_post(p, path, data)
            if path == "/api/export":
                job = f"export-{int(time.time())}"
                self.jobs[job] = {"status": "running", "progress": 0}
                style = st_mod.project_style(p, self.kits)

                def work_export():
                    try:
                        def prog(f):
                            self.jobs[job] = {"status": "running", "progress": round(f, 3)}
                        out = render.render_final(p, style, data, progress=prog, log=lambda *_: None)
                        extra = []
                        if data.get("interchange", True):
                            extra = [render.export_fcpxml(p).name, render.export_edl(p).name]
                        p.set_stage("final", "done", file=out.name)
                        self.jobs[job] = {"status": "done", "progress": 1, "file": out.name, "extra": extra,
                                          "path": str(out)}
                    except Exception as e:
                        self.jobs[job] = {"status": "error", "error": str(e)[-600:]}
                threading.Thread(target=work_export, daemon=True).start()
                return self._json({"job": job})
            if path == "/api/looks":
                f = p.root.parent / ".looks.json"
                looks = [x for x in (p.read_json(f, []) or []) if x["name"] != data.get("name")]
                if data.get("color") is not None and data.get("name"):
                    looks.append({"name": str(data["name"])[:40], "color": data["color"]})
                p.write_json(f, looks)
                return self._json(looks)
            if path.startswith("/api/sound"):
                return self.sound_post(p, path, data)
            if path == "/api/reveal":
                import platform
                import subprocess
                target = p.dir("deliverables")
                name = data.get("file")
                if name and (target / name).exists():
                    target = target / name
                if platform.system() == "Darwin":
                    subprocess.Popen(["open", "-R", str(target)] if target.is_file() else ["open", str(target)])
                return self._json({"ok": True})
            if path == "/api/render":
                job = f"render-{int(time.time())}"
                self.jobs[job] = {"status": "running"}

                def work():
                    try:
                        render.render_preview(p, log=lambda *_: None)
                        render.export_fcpxml(p)
                        render.export_edl(p)
                        self.jobs[job] = {"status": "done", "url": "renders/roughcut_preview.mp4"}
                    except Exception as e:  # surfaced to the player
                        self.jobs[job] = {"status": "error", "error": str(e)}
                threading.Thread(target=work, daemon=True).start()
                return self._json({"job": job})
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            return self._json({"error": str(e)}, 400)
        return self._json({"error": "not found"}, 404)


def jam_state(p: Project, d: dict | None = None) -> dict:
    """Parts, and the players found in each recording (for the framing picker)."""
    from . import jam
    d = d or jam.load(p)
    media = {m["id"]: m for m in p.read_json(p.media_index_path, []) or []}
    players = {}
    for mid in {x["media"] for x in d["parts"]}:
        sub = p.read_json(p.work / "jam" / f"{mid}.subjects.json") or {}
        m = media.get(mid) or {}
        players[mid] = {"players": sub.get("players") or [], "width": m.get("width"), "height": m.get("height")}
    return {**d, "players": players, "lengths": list(jam.PART_LENGTHS), "cameras": list(jam.CAMERAS)}


def sound_state(p: Project) -> dict:
    from . import analyze
    from . import edit
    from . import music
    snd = music.load_sound(p)
    media = p.read_json(p.media_index_path, []) or []
    events = {}
    for m in media:
        d = p.read_json(analyze.sounds_path(p, m["id"]))
        if d:
            events[m["id"]] = {"events": d.get("events", []), "music_ratio": d.get("music_ratio")}
    caps = analyze.capabilities()
    rc = p.read_json(p.roughcut_path)
    modes = {}
    if rc:
        edl = render.edit_list(p, rc)
        for x in music.plan_audio(p, edl, rc, snd, voice_ok=bool(caps.get("isolate"))):
            modes[x["clip"]] = x["mode"]
    all_events = [e for v in events.values() for e in v["events"]]
    return {"sound": snd, "mix": music.mix_settings(snd),
            "eq_presets": {k: {n: v[0] for n, v in d.items()} for k, d in music.EQ_PRESETS.items()},
            "eq_values": {k: {n: {**music.EQ_FLAT, **v[1]} for n, v in d.items()} for k, d in music.EQ_PRESETS.items()},
            "epidemic": bool(music.get_key()), "key_link": music.KEY_LINK, "caps": caps,
            "events": events, "modes": modes, "sfx_ideas": music.sfx_ideas(all_events),
            "formats": p.brief.get("formats") or ["16:9"],
            "mode": p.brief.get("mode") or "talking",
            "query": snd.get("query") or music.music_query(p.brief),
            "look": edit.resolve(snd, p.brief), "auto_style": edit.auto_style(p.brief),
            "styles": {k: v["label"] for k, v in edit.STYLES.items()},
            "transition_labels": edit.TRANSITION_LABELS, "motion_labels": edit.MOTION_LABELS,
            "finishes": {k: v[0] for k, v in edit.FINISHES.items()},
            "beat_edit": bool((p.read_json(p.roughcut_path) or {}).get("beat_edit")),
            "has_talk": (p.work / "roughcut_talk.json").exists()}


def serve(project: Project, port: int = 8765, open_browser: bool = True) -> ThreadingHTTPServer:
    handler = type("H", (Handler,), {"project": project, "jobs": {}})
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"rough cut player: {url}")
    if open_browser:
        webbrowser.open(url)
    return httpd
