"""The desktop app: a home screen to create projects (a few questions + pick a
footage folder), a background pipeline with progress, and the rough-cut
player for each project. Everything runs locally at http://127.0.0.1:8765."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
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
from . import relink
from .project import AUDIO_EXT, VIDEO_EXT, Project
from .server import PLAYER_DIR, Handler
from .styles import GRADES, Kits, installed_fonts

DEFAULT_LIBRARY = Path.home() / "Movies" / "obCINE Projects"
OLD_LIBRARY = Path.home() / "Movies" / "Brand Studio Projects"
MEDIA_EXT = VIDEO_EXT | AUDIO_EXT
WEIGHTS = {"ingest": (0.0, 0.25), "analyze": (0.25, 0.33), "transcribe": (0.33, 0.88),
           "parse": (0.88, 0.92), "music": (0.92, 1.0)}
STAGE_LABEL = {"ingest": "Organizing footage and syncing audio",
               "transcribe": "Transcribing (word by word)",
               "analyze": "Listening for sounds and finding the people in each shot",
               "parse": "Finding your questions and cutting dead air",
               "music": "Choosing music and timing cuts to the beat"}


def slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _-]+", "", name).strip()
    return re.sub(r"\s+", " ", s)[:60] or "Untitled"


def lines(text) -> list[str]:
    if isinstance(text, list):
        return [t.strip() for t in text if str(t).strip()]
    return [t.strip(" -•\t") for t in str(text or "").splitlines() if t.strip(" -•\t")]


def link_paths(paths: list[str], dst: Path, skip: Path | None = None) -> int:
    """Link chosen files (and/or folders) into dst. Originals stay put."""
    n = 0
    for raw in paths or []:
        src = Path(raw).expanduser()
        if not allowed_path(src):
            continue
        if src.is_dir():
            n += link_media(src, dst / src.name, skip=skip)
        elif src.is_file() and src.suffix.lower() in MEDIA_EXT:
            target = dst / src.name
            k = 2
            while target.exists() or target.is_symlink():
                if target.is_symlink() and target.resolve() == src.resolve():
                    break
                target = dst / f"{src.stem} ({k}){src.suffix}"
                k += 1
            if not target.exists():
                dst.mkdir(parents=True, exist_ok=True)
                target.symlink_to(src)
            n += 1
    return n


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


def as_list(v) -> list[str]:
    if not v:
        return []
    return [str(x) for x in v] if isinstance(v, list) else [str(v)]


def allowed_path(p: Path) -> bool:
    p = p.resolve()
    home = Path.home().resolve()
    return p == home or home in p.parents or str(p).startswith("/Volumes")


class Cancelled(Exception):
    pass


class Library:
    def __init__(self, root: Path = DEFAULT_LIBRARY):
        self.root = Path(root).expanduser()
        if self.root == DEFAULT_LIBRARY and OLD_LIBRARY.is_dir():
            self._migrate_old_library()
        self.root.mkdir(parents=True, exist_ok=True)
        self.kits = Kits(self.root)
        self.threads: dict[str, threading.Thread] = {}
        self.busy = threading.Lock()  # one project processes at a time
        self.cancel: set[str] = set()

    def _migrate_old_library(self):
        """Projects made before the obCINE rename live in "Brand Studio Projects".
        Move them over, merging into the new folder if it already exists."""
        try:
            if not self.root.exists():
                OLD_LIBRARY.rename(self.root)
                return
            for item in OLD_LIBRARY.iterdir():
                dest = self.root / item.name
                if not dest.exists():
                    item.rename(dest)
                elif item.is_dir() and dest.is_dir() and item.name == ".brand-kits":
                    for kit in item.iterdir():
                        if not (dest / kit.name).exists():
                            kit.rename(dest / kit.name)
            if not any(p for p in OLD_LIBRARY.rglob("*") if p.is_file()):
                shutil.rmtree(OLD_LIBRARY, ignore_errors=True)
        except OSError:
            pass

    def project(self, slug: str) -> Project:
        path = (self.root / slug).resolve()
        if path.parent != self.root.resolve() or not (path / "raw").is_dir():
            raise KeyError(slug)
        return Project.open(path)

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir(), key=lambda d: -d.stat().st_mtime):
            if d.name.startswith(".") or not (d / "raw").is_dir():
                continue
            p = Project(d)
            rc = p.read_json(p.roughcut_path)
            out.append({"slug": d.name, "title": p.brief.get("title") or d.name,
                        "created": p.read_json(p.work / "source.json", {}).get("created"),
                        "job": self.job(p), "approved": bool(rc and rc.get("approved")),
                        "stats": summarize(rc) if rc else None,
                        "questions": len(p.brief.get("survey_questions") or []),
                        "mode": p.brief.get("mode") or "talking",
                        "missing": len(relink.missing(p))})
        return out

    def create(self, data: dict) -> Project:
        name = slugify(data.get("title") or "Untitled")
        slug, i = name, 2
        while (self.root / slug).exists():
            slug, i = f"{name} {i}", i + 1
        from . import modes
        mode = data.get("mode") if data.get("mode") in modes.MODES else "talking"
        src_music = data.get("music_source") if data.get("music_source") in modes.MUSIC_SOURCES \
            else modes.MODES[mode]["music"]
        footage = as_list(data.get("footage"))
        slides = as_list(data.get("slides"))
        song = (data.get("song") or "").strip()
        ok = lambda f: Path(f).expanduser().exists() and allowed_path(Path(f).expanduser())  # noqa: E731
        if mode == "presentation":
            if not slides or not all(ok(f) for f in slides):
                raise ValueError("Choose your presentation (PDF, Keynote or PowerPoint) or slide images.")
        if (footage or mode != "presentation") and (not footage or not all(ok(f) for f in footage)):
            raise ValueError("Choose the clips (or a folder) on this Mac or an attached drive.")
        if src_music == "own" and not (song and ok(song)):
            raise ValueError("Choose your song, or pick another music option.")
        p = Project.init(self.root / slug)
        brief = p.read_json(p.brief_path)
        brief.update(title=data.get("title") or slug,
                     creative_direction=data.get("creative_direction", ""),
                     survey_questions=lines(data.get("survey_questions")),
                     objectives=lines(data.get("objectives")),
                     formats=data.get("formats") or ["16:9"],
                     audience=data.get("audience", ""),
                     target_length_s=data.get("target_length_s") or None,
                     pick_best=data.get("pick_best", True),
                     performance=data.get("performance") or "quiet",
                     brand_kit=data.get("brand_kit") or None,
                     mode=mode, music_source=src_music, music=src_music != "none",
                     song_start=data.get("song_start") if data.get("song_start") in ("auto", "beginning") else "auto",
                     parts=max(1, min(10, int(data.get("parts") or 5))))
        p.write_json(p.brief_path, brief)
        counts = {"raw": link_paths(footage, p.dir("raw"), skip=self.root)}
        for key in ("references", "broll"):
            if data.get(key):
                counts[key] = link_paths(as_list(data[key]), p.dir(key), skip=self.root)
        p.write_json(p.work / "source.json", {
            "footage": footage, "references": data.get("references"),
            "broll": data.get("broll"), "counts": counts, "song": song or None, "slides": slides or None,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if not counts["raw"] and mode != "presentation":
            shutil.rmtree(p.root, ignore_errors=True)
            raise ValueError("None of the chosen items are video or audio files.")
        return p

    # pipeline ------------------------------------------------------------------
    def job(self, p: Project) -> dict:
        j = p.read_json(p.work / "job.json", {"status": "idle"})
        t = self.threads.get(p.root.name)
        if j.get("status") == "running" and not (t and t.is_alive()):
            # left over from a run that was quit or crashed
            j.update(status="error", message="Processing stopped before it finished. "
                                             "Try again picks up where it left off.")
            p.write_json(p.work / "job.json", j)
        return j

    def stop(self, p: Project) -> None:
        self.cancel.add(p.root.name)

    def delete(self, p: Project) -> None:
        """Remove the project folder: only links to the originals and files the
        app generated. The original footage is never touched."""
        self.stop(p)
        t = self.threads.get(p.root.name)
        if t and t.is_alive():
            t.join(timeout=30)
        shutil.rmtree(p.root)  # rmtree removes symlinks themselves, not their targets

    def start(self, p: Project, force_parse: bool = True, redo: bool = False) -> None:
        slug = p.root.name
        t = self.threads.get(slug)
        if t and t.is_alive():
            return
        t = threading.Thread(target=self._run, args=(p, redo), daemon=True)
        self.threads[slug] = t
        t.start()

    def _run(self, p: Project, redo: bool = False) -> None:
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
                if p.root.name in self.cancel:
                    raise Cancelled()
                if time.time() - last[0] < 0.5 and frac < 1:
                    return
                last[0] = time.time()
                state.update(stage=stage, message=STAGE_LABEL[stage], progress=round(a + (b - a) * frac, 3))
                save()
            return f
        if not self.busy.acquire(blocking=False):
            state.update(message="Waiting for another project to finish")
            save()
            self.busy.acquire()
        try:
            quiet = p.brief.get("performance", "quiet") != "fast"
            os.environ["STUDIO_QUIET"] = "1" if quiet else "0"
            save()
            from . import modes
            mode = modes.mode_of(p.brief)
            if mode == "presentation":
                return self._run_slides(p, state, save, log, prog)
            if mode == "jam":
                return self._run_jam(p, state, save, log, prog)
            prog("ingest")(0)
            ingest_mod.ingest(p, log=log, progress=prog("ingest"))
            prog("analyze")(0)
            from . import analyze as an_mod
            an_mod.analyze(p, log=log, progress=prog("analyze"), force=redo)
            if not modes.MODES[mode]["transcribe"]:
                return self._run_beat(p, state, save, log, prog)
            prog("transcribe")(0)
            backend, model = tr_mod.best_backend(quiet)
            log(f"speech model: {backend} / {model} (first run downloads it)")
            tr_mod.transcribe(p, backend=backend, model=model, log=log, progress=prog("transcribe"),
                              force=redo)
            prog("parse")(0)
            rc = parse_mod.parse(p, log=log)
            prog("music")(0)
            try:
                if modes.music_source(p.brief) == "own":
                    own_song_for_talk(p, log=log)
                else:
                    auto_music(p, log=log)
            except Exception as e:  # noqa: BLE001 - music is optional
                log(f"music: {e}")
            rc = p.read_json(p.roughcut_path)
            s = summarize(rc)
            state.update(status="done", progress=1.0, stage="review",
                         message=f"Rough cut ready: {s['enabled']} clips, "
                                 f"{s['raw_s'] / 60:.1f} min of speech cut to {s['cut_s'] / 60:.1f} min",
                         finished=time.time())
            save()
        except Cancelled:
            state.update(status="error", message="Stopped. Try again picks up where it left off.")
            save()
        except Exception as e:
            msg = str(e) or e.__class__.__name__
            if "Operation not permitted" in msg:  # macOS privacy (TV / Photos / Music libraries, some drives)
                msg = ("Your Mac blocked obCINE from reading this footage. Copy the clips into an ordinary folder "
                       "such as Movies and start again with the copies, or allow access in System Settings › "
                       "Privacy & Security (Media & Apple Music, or Files and Folders), then click Try again.")
            state.update(status="error", message=msg)
            log(traceback.format_exc()[-1500:])
        finally:
            self.cancel.discard(p.root.name)
            self.busy.release()


    def _run_beat(self, p: Project, state: dict, save, log, prog) -> None:
        """Music video / no talking: no transcription. Get the song (theirs,
        Epidemic's or none) and cut the footage to it."""
        from . import modes
        prog("music")(0)
        src = modes.music_source(p.brief)
        snd = load_sound_safe(p)
        if src == "own" and not snd.get("track"):
            song = p.read_json(p.work / "source.json", {}).get("song")
            if song:
                try:
                    t = modes.use_own_song(p, Path(song))
                    log(f"song: {t['title']} ({t['bpm']:.0f} BPM, {t['duration']:.0f}s)")
                except (OSError, ValueError) as e:  # moved or unreadable: cut without it
                    log(f"song: {e}")
        elif src == "epidemic" and not snd.get("track"):
            try:
                auto_music(p, log=log, length=float(p.brief.get("target_length_s") or 60))
            except Exception as e:  # noqa: BLE001 - fall back to a cut without music
                log(f"music: {e}")
        rc = modes.build_cut(p, log=log)
        s = summarize(rc)
        has = bool(load_sound_safe(p).get("track"))
        state.update(status="done", progress=1.0, stage="review", finished=time.time(),
                     message=f"{'Beat edit' if has else 'Edit'} ready: {len(rc['clips'])} shots, "
                             f"{s['cut_s']:.0f} s{' on the beat' if has else ''}")
        save()

    def _run_jam(self, p: Project, state: dict, save, log, prog) -> None:
        """A jam: no transcription, no music. Listen to each recording, find
        its best parts and the players in shot, and open the best part."""
        from . import jam
        prog("ingest")(0)
        ingest_mod.ingest(p, log=log, progress=prog("ingest"))
        prog("music")(0)
        n = int(p.brief.get("parts") or 5)
        d = jam.find_parts(p, float(p.brief.get("target_length_s") or 30), n=n, log=log)
        if not d["parts"]:
            raise ValueError("No part of the recording is long enough for that length. Pick a shorter one.")
        best = min(d["parts"], key=lambda x: x.get("rank", 99))
        jam.open_part(p, best["id"])
        state.update(status="done", progress=1.0, stage="review", finished=time.time(),
                     message=f"{len(d['parts'])} parts found. Tick the ones to export.")
        save()

    def _run_slides(self, p: Project, state: dict, save, log, prog) -> None:
        """Presentation: slides become stills for the Record studio, and any
        clips chosen too are prepared as usual (no rough cut until you record)."""
        from . import capture, modes
        prog("ingest")(0)
        have = {s["name"] for s in capture.list_stills(p)}
        if not any(n for n in have if not n.endswith("cutout.png")):
            for f in p.read_json(p.work / "source.json", {}).get("slides") or []:
                modes.import_slides(p, Path(f), log=log)
        if any(p.dir("raw").iterdir()):
            ingest_mod.ingest(p, log=log, progress=prog("ingest"))
        src = modes.music_source(p.brief)
        if not load_sound_safe(p).get("track"):
            try:
                if src == "own" and p.read_json(p.work / "source.json", {}).get("song"):
                    modes.use_own_song(p, Path(p.read_json(p.work / "source.json", {})["song"]))
                elif src == "epidemic":
                    auto_music(p, log=log, length=float(p.brief.get("target_length_s") or 60))
            except Exception as e:  # noqa: BLE001 - music is optional
                log(f"music: {e}")
        n = len([s for s in capture.list_stills(p) if not s["cutout"]])
        state.update(status="done", progress=1.0, stage="record", finished=time.time(), slides=n,
                     message=f"{n} slides ready. Open Record to narrate over them.")
        save()


def own_song_for_talk(p: Project, log=print) -> None:
    """Talking video with the user's own song under it: cuts move to its beat."""
    from . import modes
    from . import music as mu
    snd = mu.load_sound(p)
    if snd.get("track"):
        t = snd["track"]
    else:
        song = p.read_json(p.work / "source.json", {}).get("song")
        if not song:
            return
        t = modes.use_own_song(p, Path(song))
    rc = p.read_json(p.roughcut_path)
    snd = mu.load_sound(p)
    if rc and snd.get("beats"):
        media = {m["id"]: m for m in p.read_json(p.media_index_path, [])}
        moved = mu.snap_to_beats(rc, media, snd["beats"], mu.beat_offset(snd), every=snd.get("snap_every") or 1)
        p.write_json(p.roughcut_path, rc)
        log(f"music: {t['title']} (your song); {moved} cuts on the beat")


def load_sound_safe(p: Project) -> dict:
    from . import music as mu
    return mu.load_sound(p)


def auto_music(p: Project, log=print, length: float | None = None) -> dict | None:
    """If Epidemic Sound is connected and the project wants music, pick the
    best match for the brief, fit it to the cut's length and snap the cuts to
    its beat."""
    from . import music as mu
    from . import render as render_mod
    from . import styles as styles_mod
    from . import modes
    sound = mu.load_sound(p)
    if not sound.get("track") and (not mu.get_key() or modes.music_source(p.brief) != "epidemic"):
        return None
    if length and sound.get("track"):
        return sound["track"]
    if length:  # no cut yet (music video / no talking): find a song for the wanted length
        found = mu.search_music(mu.Epidemic(), mu.music_query(p.brief), n=6)
        if not found:
            return None
        track = mu.fetch_track(mu.Epidemic(), found[0], mu.music_dir(p))
        bt = mu.beat_times(mu.music_dir(p) / track["file"], track.get("bpm"))
        mu.save_sound(p, {"track": track, "beats": bt["beats"], "suggestions": found, "music": True})
        log(f"music: {track['title']}")
        return track
    rc = p.read_json(p.roughcut_path)
    if sound.get("track"):  # re-run: keep the chosen music, re-time the new cut to it
        if sound.get("beats"):
            media = {m["id"]: m for m in p.read_json(p.media_index_path, [])}
            if mu.snap_to_beats(rc, media, sound["beats"], mu.beat_offset(sound),
                                every=sound.get("snap_every") or 1):
                p.write_json(p.roughcut_path, rc)
        return sound["track"]
    edl = render_mod.edit_list(p, rc)
    if not edl:
        return None
    kit = None
    if p.brief.get("brand_kit"):
        kit = styles_mod.Kits(p.root.parent).get(p.brief["brand_kit"])
    client = mu.Epidemic()
    q = mu.music_query(p.brief, kit)
    found = mu.search_music(client, q, n=6)
    if not found:
        return None
    total = edl[-1]["rec_out"]
    fit = sound.get("fit") == "fit_music"
    track = mu.fetch_track(client, found[0], mu.music_dir(p), target_s=(total + 3) if fit else None)
    bt = mu.beat_times(mu.music_dir(p) / track["file"], track.get("bpm"))
    media = {m["id"]: m for m in p.read_json(p.media_index_path, [])}
    moved = mu.snap_to_beats(rc, media, bt["beats"], every=sound.get("snap_every") or 1)
    if moved:
        p.write_json(p.roughcut_path, rc)
    mu.save_sound(p, {"track": track, "beats": bt["beats"], "suggestions": found, "query": q})
    log(f"music: {track['title']} ({q}); {moved} cuts on the beat")
    return track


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


FILE_TYPES = {"media": ("public.movie", "public.audio"), "song": ("public.audio",),
              "slides": ("com.adobe.pdf", "public.presentation", "com.apple.iwork.keynote.key",
                         "org.openxmlformats.presentationml.presentation", "com.microsoft.powerpoint.ppt",
                         "public.image")}


def choose_files(prompt: str, types=("public.movie", "public.audio"), multiple: bool = True) -> list[str]:
    """Native macOS file dialog, Cmd-click for several. [] if cancelled."""
    if platform.system() != "Darwin":
        return []
    tlist = ", ".join(f'"{t}"' for t in types)
    script = ('activate\n'
              f'set fs to choose file with prompt "{prompt}" of type {{{tlist}}} '
              + ('with multiple selections allowed ' if multiple else '') +
              'default location (path to movies folder)\n'
              'if class of fs is not list then set fs to {fs}\n'
              'set out to ""\n'
              'repeat with f in fs\n'
              'set out to out & POSIX path of f & linefeed\n'
              'end repeat\n'
              'return out')
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return [l for l in r.stdout.splitlines() if l.strip()] if r.returncode == 0 else []


def describe_files(paths: list[str]) -> list[dict]:
    out = []
    for f in paths:
        p = Path(f)
        info = {"path": f, "name": p.name, "gb": round(p.stat().st_size / 1e9, 2) if p.exists() else 0}
        try:
            pr = ingest_mod.probe(p)
            info.update(duration=round(pr["duration"], 1), height=pr.get("height"))
        except Exception:
            pass
        out.append(info)
    return out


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
        if path in ("/kits", "/kits/"):
            return self._file(PLAYER_DIR / "kits.html")
        if path == "/api/library":
            return self._json({"root": str(self.library.root), "projects": self.library.list(),
                               "machine": f"{platform.system()} {platform.machine()}"})
        if path == "/api/kits":
            return self._json({"kits": self.library.kits.list(),
                               "grades": {k: v["label"] for k, v in GRADES.items()}})
        if path == "/api/music/status":
            from . import analyze as an_mod
            from . import music as mu
            if not hasattr(self.library, "_caps"):
                self.library._caps = an_mod.capabilities()
            return self._json({"epidemic": bool(mu.get_key()), "key_link": mu.KEY_LINK,
                               "helper": self.library._caps})
        if path == "/api/fonts":
            if not hasattr(self.library, "_fonts"):
                self.library._fonts = installed_fonts()
            return self._json(self.library._fonts)
        if path.startswith("/kits/") or path.startswith("/player/"):
            return self.project_get(None, path)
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
                self.library.start(p, redo=bool(data.get("redo")))
                return self._json({"ok": True})
            if m := re.match(r"^/api/projects/([^/]+)/stop$", path):
                self.library.stop(self.library.project(m.group(1)))
                return self._json({"ok": True})
            if m := re.match(r"^/api/projects/([^/]+)/delete$", path):
                self.library.delete(self.library.project(m.group(1)))
                return self._json({"ok": True})
            if m := re.match(r"^/api/projects/([^/]+)/find-footage$", path):
                p = self.library.project(m.group(1))
                folder = data.get("folder") or choose_folder("Choose the folder your footage moved to")
                if not folder:
                    return self._json({"cancelled": True})
                if not allowed_path(Path(folder).expanduser()):
                    return self._json({"error": "Choose a folder on this Mac or an attached drive."}, 400)
                try:
                    return self._json(relink.relink(p, folder))
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
            if m := re.match(r"^/api/projects/([^/]+)/reveal$", path):
                p = self.library.project(m.group(1))
                if platform.system() == "Darwin":
                    subprocess.Popen(["open", str(p.root)])
                return self._json({"ok": True, "path": str(p.root)})
            if path == "/api/music/key":
                from . import music as mu
                key = (data.get("key") or "").strip()
                if not key:
                    mu.clear_key()
                    return self._json({"epidemic": False})
                try:
                    mu.search_music(mu.Epidemic(key=key), "calm acoustic", n=1)
                except mu.MusicError as e:
                    return self._json({"error": str(e)}, 400)
                mu.set_key(key)
                return self._json({"epidemic": True})
            if path == "/api/kits":
                return self._json(self.library.kits.save(data))
            if m := re.match(r"^/api/kits/([^/]+)/file$", path):
                role = data.get("role")
                kid = m.group(1)
                if data.get("path"):  # e.g. an installed font picked from the list
                    src = Path(data["path"])
                else:
                    types = ("public.image",) if role.startswith("logo") else ("public.font",)
                    got = choose_files("Choose the " + ("logo" if role.startswith("logo") else "font") + " file",
                                       types, multiple=False)
                    if not got:
                        return self._json({"cancelled": True})
                    src = Path(got[0])
                if not src.is_file():
                    return self._json({"error": "file not found"}, 400)
                return self._json(self.library.kits.add_file(kid, src, role))
            if m := re.match(r"^/api/kits/([^/]+)/delete$", path):
                self.library.kits.delete(m.group(1))
                return self._json({"ok": True})
            if path == "/api/choose-files":
                prompt = str(data.get("prompt") or "Choose your clips")[:120].replace('"', "'")
                kind = data.get("kind")
                types = FILE_TYPES.get(kind, FILE_TYPES["media"])
                files = choose_files(prompt, types=types, multiple=kind not in ("song",))
                return self._json({"files": describe_files(files)})
            if path == "/api/describe-files":
                return self._json({"files": describe_files([f for f in as_list(data.get("paths"))
                                                            if allowed_path(Path(f))])})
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
                                        "project": None, "kits": library.kits})
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    ref.append(httpd)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"obCINE: {url}  (projects in {library.root})", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    return httpd
