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
from urllib.parse import unquote, urlparse

from . import render
from .parse import summarize
from .project import Project

PLAYER_DIR = Path(__file__).parent / "player"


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


class Handler(BaseHTTPRequestHandler):
    project: Project
    jobs: dict = {}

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

    def _file(self, path: Path):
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
            else:
                start = size - int(m.group(2))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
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
        if path in ("", "/", "/roughcut"):
            return self._file(PLAYER_DIR / "roughcut.html")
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
        if path.startswith("/media/"):
            mid = path[len("/media/"):]
            m = next((m for m in p.read_json(p.media_index_path, []) if m["id"] == mid), None)
            if not m:
                return self._json({"error": "unknown media"}, 404)
            return self._file(p.root / (m.get("proxy") or m["path"]))
        if path.startswith("/api/peaks/"):
            return self._json(peaks(p, path.rsplit("/", 1)[1]))
        if path == "/renders/roughcut_preview.mp4":
            return self._file(p.work / "renders" / "roughcut_preview.mp4")
        if path.startswith("/api/job/"):
            return self._json(self.jobs.get(path.rsplit("/", 1)[1], {"status": "unknown"}))
        return self._json({"error": "not found"}, 404)

    def project_post(self, p: Project, path: str):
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
                p.set_stage("rough_cut", "approved" if data.get("approved") else "awaiting_approval")
                return self._json({"ok": True, "stats": summarize(data)})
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


def serve(project: Project, port: int = 8765, open_browser: bool = True) -> ThreadingHTTPServer:
    handler = type("H", (Handler,), {"project": project, "jobs": {}})
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"rough cut player: {url}")
    if open_browser:
        webbrowser.open(url)
    return httpd
