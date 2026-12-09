"""The desktop app: a home screen to create projects (a few questions + pick a
footage folder), a background pipeline with progress, and the rough-cut
player for each project. Everything runs locally at http://127.0.0.1:8765."""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import threading
import time
import traceback
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import ingest as ingest_mod
from . import parse as parse_mod
from . import transcribe as tr_mod
from .parse import summarize
from .project import AUDIO_EXT, VIDEO_EXT, Project
from .server import PLAYER_DIR, Handler

DEFAULT_LIBRARY = Path.home() / "Movies" / "Brand Studio Projects"
MEDIA_EXT = VIDEO_EXT | AUDIO_EXT
WEIGHTS = {"ingest": (0.0, 0.3), "transcribe": (0.3, 0.92), "parse": (0.92, 1.0)}
STAGE_LABEL = {"ingest": "Organizing footage and syncing audio",
               "transcribe": "Transcribing (word by word)",
               "parse": "Finding your questions and cutting dead air"}


def slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _-]+", "", name).strip()
    return re.sub(r"\s+", " ", s)[:60] or "Untitled"


def lines(text) -> list[str]:
    if isinstance(text, list):
        return [t.strip() for t in text if str(t).strip()]
    return [t.strip(" -•\t") for t in str(text or "").splitlines() if t.strip(" -•\t")]


def link_media(src: Path, dst: Path, skip: Path | None = None) -> int:
    """Symlink every video/audio file under src into dst, keeping subfolders.
    Originals are never moved or copied."""
    n = 0
    for root, dirs, files in os.walk(src):
        rp = Path(root)
        dirs[:] = [d for d in dirs if not d.startswith(".")
                   and not (skip and (rp / d).resolve() == skip.resolve())]
        for f in files:
            if f.startswith(".") or Path(f).suffix.lower() not in MEDIA_EXT:
                continue
            target = dst / (rp / f).relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(rp / f)
            n += 1
    return n


def allowed_path(p: Path) -> bool:
    p = p.resolve()
    home = Path.home().resolve()
    return p == home or home in p.parents or str(p).startswith("/Volumes")


class Library:
    def __init__(self, root: Path = DEFAULT_LIBRARY):
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.threads: dict[str, threading.Thread] = {}

    def project(self, slug: str) -> Project:
        path = (self.root / slug).resolve()
        if path.parent != self.root.resolve() or not (path / "raw").is_dir():
            raise KeyError(slug)
        return Project.open(path)

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir(), key=lambda d: -d.stat().st_mtime):
            if not (d / "raw").is_dir():
                continue
            p = Project(d)
            rc = p.read_json(p.roughcut_path)
            out.append({"slug": d.name, "title": p.brief.get("title") or d.name,
                        "created": p.read_json(p.work / "source.json", {}).get("created"),
                        "job": self.job(p), "approved": bool(rc and rc.get("approved")),
                        "stats": summarize(rc) if rc else None,
                        "questions": len(p.brief.get("survey_questions") or [])})
        return out

    def create(self, data: dict) -> Project:
        name = slugify(data.get("title") or "Untitled")
        slug, i = name, 2
        while (self.root / slug).exists():
            slug, i = f"{name} {i}", i + 1
        footage = Path(data["footage"]).expanduser()
        if not footage.is_dir() or not allowed_path(footage):
            raise ValueError("Pick a footage folder on this Mac or an attached drive.")
        p = Project.init(self.root / slug)
        brief = p.read_json(p.brief_path)
        brief.update(title=data.get("title") or slug,
                     creative_direction=data.get("creative_direction", ""),
                     survey_questions=lines(data.get("survey_questions")),
                     objectives=lines(data.get("objectives")),
                     formats=data.get("formats") or ["16:9"],
                     audience=data.get("audience", ""))
        p.write_json(p.brief_path, brief)
        counts = {"raw": link_media(footage, p.dir("raw"), skip=self.root)}
        for key, folder in (("references", "references"), ("broll", "broll")):
            if data.get(key):
                src = Path(data[key]).expanduser()
                if src.is_dir() and allowed_path(src):
                    counts[folder] = link_media(src, p.dir(folder), skip=self.root)
        p.write_json(p.work / "source.json", {
            "footage": str(footage), "references": data.get("references"),
            "broll": data.get("broll"), "counts": counts,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if not counts["raw"]:
            raise ValueError(f"No video or audio files found in {footage}.")
        return p

    # pipeline ------------------------------------------------------------------
    @staticmethod
    def job(p: Project) -> dict:
        return p.read_json(p.work / "job.json", {"status": "idle"})

    def start(self, p: Project, force_parse: bool = True) -> None:
        slug = p.root.name
        t = self.threads.get(slug)
        if t and t.is_alive():
            return
        t = threading.Thread(target=self._run, args=(p,), daemon=True)
        self.threads[slug] = t
        t.start()

    def _run(self, p: Project) -> None:
        state = {"status": "running", "stage": "ingest", "progress": 0.0,
                 "message": STAGE_LABEL["ingest"], "started": time.time(), "log": []}

        def save():
            p.write_json(p.work / "job.json", state)

        def log(msg):
            state["log"] = (state["log"] + [str(msg)])[-30:]
            save()

        def prog(stage):
            a, b = WEIGHTS[stage]
            last = [0.0]

            def f(frac):
                if time.time() - last[0] < 0.5 and frac < 1:
                    return
                last[0] = time.time()
                state.update(stage=stage, message=STAGE_LABEL[stage], progress=round(a + (b - a) * frac, 3))
                save()
            return f
        try:
            save()
            prog("ingest")(0)
            ingest_mod.ingest(p, log=log, progress=prog("ingest"))
            prog("transcribe")(0)
            backend, model = tr_mod.best_backend()
            log(f"speech model: {backend} / {model} (first run downloads it)")
            tr_mod.transcribe(p, backend=backend, model=model, log=log, progress=prog("transcribe"))
            prog("parse")(0)
            rc = parse_mod.parse(p, log=log)
            s = summarize(rc)
            state.update(status="done", progress=1.0, stage="review",
                         message=f"Rough cut ready: {s['enabled']} clips, "
                                 f"{s['raw_s'] / 60:.1f} min of speech cut to {s['cut_s'] / 60:.1f} min",
                         finished=time.time())
            save()
        except Exception as e:
            state.update(status="error", message=str(e) or e.__class__.__name__)
            log(traceback.format_exc()[-1500:])


def browse(path: str | None) -> dict:
    home = Path.home()
    p = Path(path).expanduser() if path else home
    if not p.is_dir() or not allowed_path(p):
        p = home
    dirs, here = [], 0
    try:
        entries = sorted(p.iterdir(), key=lambda e: e.name.lower())
    except PermissionError:
        entries = []
    for e in entries:
        if e.name.startswith(".") or e.name == "Library":
            continue
        try:
            if e.is_dir():
                dirs.append({"name": e.name, "path": str(e)})
            elif e.suffix.lower() in MEDIA_EXT:
                here += 1
        except OSError:
            continue
    shortcuts = [{"name": n, "path": str(home / n)} for n in
                 ("Movies", "Desktop", "Documents", "Downloads", "Pictures")
                 if (home / n).is_dir()]
    vols = Path("/Volumes")
    if vols.is_dir():
        shortcuts += [{"name": v.name, "path": str(v)} for v in vols.iterdir()
                      if v.is_dir() and not v.name.startswith(".") and v.name != "Macintosh HD"]
    return {"path": str(p), "parent": str(p.parent) if p != home and allowed_path(p.parent) else None,
            "dirs": dirs, "media_here": here, "shortcuts": shortcuts, "home": str(home)}


def count_media(path: str, cap: int = 5000) -> dict:
    p = Path(path).expanduser()
    n = size = seen = 0
    for root, dirs, files in os.walk(p):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            seen += 1
            if Path(f).suffix.lower() in MEDIA_EXT:
                n += 1
                try:
                    size += (Path(root) / f).stat().st_size
                except OSError:
                    pass
        if seen > cap:
            break
    return {"files": n, "gb": round(size / 1e9, 2), "partial": seen > cap}


def choose_folder(prompt: str = "Choose the folder with your footage") -> str | None:
    """Native macOS folder dialog (brought to the front). None if cancelled."""
    if platform.system() != "Darwin":
        return None
    script = ('activate\n'
              f'set f to choose folder with prompt "{prompt}" '
              'default location (path to movies folder)\n'
              'POSIX path of f')
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    path = r.stdout.strip()
    return path.rstrip("/") or None if r.returncode == 0 else None


class AppHandler(Handler):
    library: Library
    server_ref: list

    def do_GET(self):
        u = urlparse(self.path)
        path = unquote(u.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if m := re.match(r"^/p/([^/]+)(/.*)?$", path):
            try:
                p = self.library.project(unquote(m.group(1)))
            except KeyError:
                return self._json({"error": "unknown project"}, 404)
            if m.group(2) is None:  # /p/slug -> /p/slug/ so relative URLs work
                self.send_response(301)
                self.send_header("Location", path + "/")
                self.end_headers()
                return
            return self.project_get(p, m.group(2))
        if path in ("/", "/index.html"):
            return self._file(PLAYER_DIR / "home.html")
        if path == "/api/library":
            return self._json({"root": str(self.library.root), "projects": self.library.list(),
                               "machine": f"{platform.system()} {platform.machine()}"})
        if path == "/api/browse":
            return self._json(browse(q.get("path")))
        if path == "/api/count":
            return self._json(count_media(q["path"]))
        if m := re.match(r"^/api/projects/([^/]+)/job$", path):
            try:
                return self._json(self.library.job(self.library.project(m.group(1))))
            except KeyError:
                return self._json({"error": "unknown project"}, 404)
        return Handler.project_get(self, None, path) if path == "/favicon.ico" else \
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = unquote(urlparse(self.path).path)
        if m := re.match(r"^/p/([^/]+)(/.*)$", path):
            try:
                p = self.library.project(m.group(1))
            except KeyError:
                return self._json({"error": "unknown project"}, 404)
            return self.project_post(p, m.group(2))
        try:
            data = self._body()
            if path == "/api/projects":
                p = self.library.create(data)
                self.library.start(p)
                return self._json({"slug": p.root.name})
            if m := re.match(r"^/api/projects/([^/]+)/run$", path):
                p = self.library.project(m.group(1))
                if data.get("brief"):
                    b = p.read_json(p.brief_path)
                    for k in ("survey_questions", "objectives"):
                        if k in data["brief"]:
                            b[k] = lines(data["brief"][k])
                    for k in ("title", "creative_direction"):
                        if k in data["brief"]:
                            b[k] = data["brief"][k]
                    p.write_json(p.brief_path, b)
                self.library.start(p)
                return self._json({"ok": True})
            if m := re.match(r"^/api/projects/([^/]+)/reveal$", path):
                p = self.library.project(m.group(1))
                if platform.system() == "Darwin":
                    subprocess.Popen(["open", str(p.root)])
                return self._json({"ok": True, "path": str(p.root)})
            if path == "/api/choose-folder":
                chosen = choose_folder(str(data.get("prompt") or "Choose a folder")[:120].replace('"', "'"))
                if not chosen:
                    return self._json({"cancelled": True})
                return self._json({"path": chosen, **count_media(chosen)})
            if path == "/api/quit":
                self._json({"ok": True})
                threading.Thread(target=self.server_ref[0].shutdown, daemon=True).start()
                return
        except KeyError as e:
            return self._json({"error": f"unknown project {e}"}, 404)
        except (ValueError, json.JSONDecodeError) as e:
            return self._json({"error": str(e)}, 400)
        return self._json({"error": "not found"}, 404)


def serve_app(library: Library | None = None, port: int = 8765, open_browser: bool = True):
    from .tools import ensure_ffmpeg
    ensure_ffmpeg()
    library = library or Library()
    ref: list = []
    handler = type("A", (AppHandler,), {"library": library, "jobs": {}, "server_ref": ref,
                                        "project": None})
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    ref.append(httpd)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"Brand Studio: {url}  (projects in {library.root})", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    return httpd
