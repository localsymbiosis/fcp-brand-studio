"""Stage 1b: look and listen. Uses the obcine-helper tool (Apple's built-in
SoundAnalysis, Vision and voice isolation, nothing to download) when it is
installed; everything here degrades gracefully without it.

- sounds:   what's audible besides speech (hammering, saw, wind, music…)
- subjects: where the people / faces are in each shot, for vertical reframing
- voice:    a copy of a clip's audio with music and noise removed
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .project import Project

SUPPORT = Path.home() / "Library" / "Application Support" / "Brand Studio"


class Unavailable(RuntimeError):
    pass


def helper_path() -> str | None:
    p = os.environ.get("STUDIO_HELPER") or str(SUPPORT / "bin" / "obcine-helper")
    return p if Path(p).is_file() and os.access(p, os.X_OK) else None


def run_helper(*args: str, timeout: float = 3600) -> dict:
    h = helper_path()
    if not h:
        raise Unavailable("helper not installed")
    cmd = [h, *args]
    if Path("/usr/sbin/taskpolicy").exists():
        cmd = ["/usr/sbin/taskpolicy", "-c", "utility", *cmd]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode == 3:
        raise Unavailable(r.stderr.strip())
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-1000:] or "helper failed")
    return json.loads(r.stdout.strip().splitlines()[-1])


_CAPS: dict = {}


def capabilities() -> dict:
    key = helper_path() or ""
    if key not in _CAPS:
        try:
            _CAPS[key] = run_helper("check", timeout=30)
        except Exception:  # noqa: BLE001
            _CAPS[key] = {"sounds": False, "subjects": False, "isolate": False}
    return _CAPS[key]


# sounds ----------------------------------------------------------------------

QUIET_LABELS = {"silence", "speech", "speech_synthesizer", "conversation", "narration_monologue",
                "male_speech_man_speaking", "female_speech_woman_speaking", "child_speech_kid_speaking",
                "whispering", "babbling", "music"}
MUSIC_LABELS = {"music", "musical_instrument", "guitar", "piano", "drum", "drum_kit", "synthesizer",
                "acoustic_guitar", "electric_guitar", "bass_guitar", "orchestra", "plucked_string_instrument",
                "keyboard_musical", "mallet_percussion", "marimba_xylophone", "gong", "percussion", "cymbal",
                "bell", "chime", "glockenspiel", "vibraphone", "harp", "violin_fiddle", "cello", "bowed_string_instrument",
                "brass_instrument", "trumpet", "flute", "wind_instrument", "organ", "electronic_organ", "tabla",
                "snare_drum", "bass_drum", "timpani", "tambourine", "rattle_instrument", "singing", "choir",
                "humming", "electric_piano", "hammond_organ", "steelpan", "ukulele", "banjo", "mandolin", "sitar",
                "zither", "harmonica", "accordion", "saxophone", "clarinet", "trombone", "french_horn",
                "tubular_bells", "wind_chime", "rhythm", "beat"}
# Sounds worth showing when there's music under everything: real-world things,
# not instrument timbres the classifier mistakes for phones, bowls or dryers.
REAL_WORLD = ("hammer", "saw", "chainsaw", "drill", "power_tool", "wood", "chopping", "knock", "door",
              "footsteps", "laughter", "applause", "cheering", "crowd", "dog", "bark", "cat", "bird", "rooster",
              "wind", "rain", "thunder", "water", "stream", "ocean", "fire", "crackle", "engine", "car", "truck",
              "vehicle", "motorcycle", "train", "aircraft", "helicopter", "boat", "tools", "scrape", "sanding",
              "typing", "writing", "click", "breathing", "cough", "sneeze", "clapping", "children", "baby",
              "glass", "dishes", "cutlery", "frying", "sizzle", "chewing", "zipper", "keys", "coin")
# things the classifier "hears" in music beds; ignore unless very confident
UNLIKELY = {"foghorn", "telephone", "ringtone", "vacuum_cleaner", "blender", "hair_dryer", "siren",
            "alarm_clock", "smoke_detector", "civil_defense_siren", "air_horn", "telephone_bell_ringing"}


def pretty(label: str) -> str:
    return label.replace("_", " ").strip()


def summarize_sounds(windows: list[dict], min_conf: float = 0.35) -> dict:
    """Merge per-window classes into events: [{s, e, label, conf}], plus how
    much of the clip has music under it."""
    events: list[dict] = []
    music = sum(1 for w in windows if any(l[0] in MUSIC_LABELS and l[1] >= 0.3 for l in w.get("labels") or []))
    music_heavy = bool(windows) and music / len(windows) > 0.6
    for w in windows:
        labels = w.get("labels") or []
        mscore = max((l[1] for l in labels if l[0] in MUSIC_LABELS), default=0)

        def ok(l):
            if l[0] in QUIET_LABELS or l[0] in MUSIC_LABELS or l[1] < min_conf:
                return False
            real = any(k in l[0] for k in REAL_WORLD)
            if music_heavy or mscore > 0.5:
                return real and l[1] >= (min_conf if mscore <= 0.5 else 0.5)
            return l[1] >= 0.7 if l[0] in UNLIKELY else True
        top = next((l for l in labels if ok(l)), None)
        if not top:
            continue
        name = pretty(top[0])
        if events and events[-1]["label"] == name and w["s"] <= events[-1]["e"] + 0.01:
            events[-1]["e"] = w["e"]
            events[-1]["conf"] = max(events[-1]["conf"], top[1])
        else:
            events.append({"s": w["s"], "e": w["e"], "label": name, "conf": top[1]})
    # a single window is often a misfire; keep it only when the classifier is sure
    events = [e for e in events if e["e"] - e["s"] > 1.6 or e["conf"] >= 0.6]
    speech = [[w["s"], w["e"]] for w in windows if any(l[0] in QUIET_LABELS - {"silence", "music"} and l[1] >= 0.12
                                                     for l in w.get("labels") or [])]
    return {"events": events, "music_ratio": round(music / len(windows), 3) if windows else 0.0,
            "speech": speech}


def sounds_path(project: Project, mid: str) -> Path:
    return project.work / "sounds" / f"{mid}.json"


def subjects_path(project: Project, mid: str) -> Path:
    return project.work / "subjects" / f"{mid}.json"


def analyze(project: Project, log=print, progress=None, force: bool = False) -> dict:
    media = project.read_json(project.media_index_path, []) or []
    caps = capabilities()
    todo = [m for m in media if (m.get("wav") and caps.get("sounds")) or
            (m.get("proxy") and m["kind"] == "video" and caps.get("subjects"))]
    project.set_stage("analyze", "running")
    done = {"sounds": 0, "subjects": 0}
    for i, m in enumerate(todo):
        if m.get("wav") and caps.get("sounds"):
            out = sounds_path(project, m["id"])
            if force or not out.exists():
                try:
                    res = run_helper("sounds", str(project.root / m["wav"]))
                    project.write_json(out, summarize_sounds(res.get("windows") or []))
                    done["sounds"] += 1
                except Exception as e:  # noqa: BLE001 - one bad file shouldn't stop the project
                    log(f"sounds {m['path']}: {e}")
        if m.get("proxy") and m["kind"] == "video" and caps.get("subjects"):
            out = subjects_path(project, m["id"])
            if force or not out.exists():
                try:
                    res = run_helper("subjects", str(project.root / m["proxy"]), "0.5")
                    project.write_json(out, subject_centers(res))
                    done["subjects"] += 1
                except Exception as e:  # noqa: BLE001
                    log(f"subjects {m['path']}: {e}")
        if progress:
            progress((i + 1) / len(todo))
    project.set_stage("analyze", "done", **done, helper=bool(caps.get("sounds") or caps.get("subjects")))
    return done


# subjects / reframing --------------------------------------------------------

def subject_centers(res: dict) -> dict:
    """Pick the main subject in each sampled frame: the biggest confident face,
    else the biggest person, else the most salient thing. x/y are its centre
    (0..1), or None when nothing was found."""
    ts, xs, ys = [], [], []
    prev_x = None
    for f in res.get("frames") or []:
        boxes = f.get("boxes") or []
        pick = None
        for kind, min_c in (("face", 0.5), ("person", 0.4), ("salient", 0.0)):
            cand = [b for b in boxes if b["kind"] == kind and b.get("c", 1) >= min_c and b["w"] * b["h"] > 0.0004]
            if cand:
                pick = max(cand, key=lambda b: b["w"] * b["h"])
                if prev_x is not None and len(cand) > 1:
                    # stay with the person we were following unless someone is much bigger
                    near = min(cand, key=lambda b: abs(b["x"] + b["w"] / 2 - prev_x))
                    if near["w"] * near["h"] * 1.8 >= pick["w"] * pick["h"]:
                        pick = near
                if kind == "person":  # aim for the head end of a body box
                    pick = dict(pick, h=min(pick["h"], pick["w"] * 1.2))
                break
        ts.append(f["t"])
        if pick:
            prev_x = pick["x"] + pick["w"] / 2
        xs.append(round(pick["x"] + pick["w"] / 2, 4) if pick else None)
        ys.append(round(pick["y"] + pick["h"] / 2, 4) if pick else None)
    return {"aspect": res.get("aspect"), "t": ts, "x": xs, "y": ys}


def _fill(vals: list) -> list[float]:
    out, last = [], None
    first = next((v for v in vals if v is not None), 0.5)
    for v in vals:
        last = v if v is not None else (last if last is not None else first)
        out.append(last)
    return out


def _median(vals: list[float], k: int = 2) -> list[float]:
    out = []
    for i in range(len(vals)):
        w = sorted(vals[max(0, i - k): i + k + 1])
        out.append(w[len(w) // 2])
    return out


def _rdp(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(pts) < 3:
        return pts
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    best, idx = 0.0, 0
    for i in range(1, len(pts) - 1):
        x, y = pts[i]
        yl = y0 + (y1 - y0) * ((x - x0) / (x1 - x0) if x1 != x0 else 0)
        d = abs(y - yl)
        if d > best:
            best, idx = d, i
    if best <= eps:
        return [pts[0], pts[-1]]
    return _rdp(pts[: idx + 1], eps)[:-1] + _rdp(pts[idx:], eps)


def camera_path(centers: dict | None, t0: float, t1: float, crop_w: float) -> list[list[float]]:
    """Virtual camera for one piece of a clip: starts on the subject, holds
    still while they stay in the middle of the frame, and eases after them
    when they move. Returns keyframes [[source_time, crop_centre_x], ...]
    with the centre clamped so the crop never leaves the picture."""
    lo, hi = crop_w / 2, 1 - crop_w / 2
    clamp = lambda v: min(hi, max(lo, v))  # noqa: E731
    if not centers or not centers.get("t"):
        return [[round(t0, 3), 0.5], [round(t1, 3), 0.5]]
    ts = centers["t"]
    xs = _median(_fill(centers["x"]))
    sel = [i for i, t in enumerate(ts) if t0 - 0.5 <= t <= t1 + 0.5]
    if not sel:
        i = min(range(len(ts)), key=lambda j: abs(ts[j] - t0))
        v = round(clamp(xs[i]), 4)
        return [[round(t0, 3), v], [round(t1, 3), v]]
    dz = crop_w * 0.18          # subject may drift this far before the camera moves
    speed = crop_w * 0.7         # max pan, in frame-widths per second
    cam = clamp(xs[sel[0]])
    pts = [(t0, cam)]
    prev_t = t0
    for i in sel:
        t = min(max(ts[i], t0), t1)
        x = xs[i]
        if abs(x - cam) > dz:
            target = x - dz * (1 if x > cam else -1)
            step = speed * max(0.0, t - prev_t)
            cam = clamp(cam + max(-step, min(step, target - cam)))
        pts.append((t, cam))
        prev_t = t
    pts.append((t1, cam))
    pts = sorted({round(t, 3): round(c, 4) for t, c in pts}.items())
    keys = _rdp(pts, 0.006)
    while len(keys) > 40:
        keys = _rdp(keys, 0.02)
    return [list(k) for k in keys]


ASPECTS = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:5": 4 / 5}
SIZES = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350)}


def framing(project: Project, edl: list[dict], aspect: str, rc: dict | None = None) -> list[dict]:
    """Per piece of the cut, the crop path that keeps the subject in frame."""
    target = ASPECTS.get(aspect, 16 / 9)
    out, cache = [], {}
    rc = rc or project.read_json(project.roughcut_path) or {}
    frames_of = {c["id"]: c.get("frame") for c in rc.get("clips") or [] if c.get("frame")}
    for p in edl:
        m = p["media"]
        src = (m.get("width") or 16) / (m.get("height") or 9)
        crop_w = min(1.0, target / src)
        if m["id"] not in cache:
            cache[m["id"]] = project.read_json(subjects_path(project, m["id"]))
        fr = frames_of.get(p.get("clip"))
        if fr and crop_w < 0.999:  # a jam part: who's in frame was chosen
            from .jam import frame_keys
            got = frame_keys(project, m, p["in"], p["out"], crop_w, fr)
            out.append({"media": m["id"], "in": p["in"], "out": p["out"], "rec_in": p["rec_in"],
                        "crop_w": 1.0 if got.get("wide") else round(crop_w, 4), "keys": got["keys"],
                        "wide": bool(got.get("wide"))})
            continue
        keys = camera_path(cache[m["id"]], p["in"], p["out"], crop_w) if crop_w < 0.999 else []
        out.append({"media": m["id"], "in": p["in"], "out": p["out"], "rec_in": p["rec_in"],
                    "crop_w": round(crop_w, 4), "keys": keys})
    return out


def crop_expr(keys: list[list[float]], t_offset: float) -> str:
    """ffmpeg expression for the crop centre (0..1) over piece-local time t."""
    if not keys:
        return "0.5"
    ks = [(k[0] - t_offset, k[1]) for k in keys]
    expr = f"{ks[-1][1]}"
    for (ta, ca), (tb, cb) in reversed(list(zip(ks, ks[1:]))):
        if tb - ta < 1e-3 or abs(cb - ca) < 1e-4:
            seg = f"{ca}"
        else:
            seg = f"{ca}+({cb - ca:.4f})*(t-{ta:.3f})/{tb - ta:.3f}"
        expr = f"if(lt(t,{tb:.3f}),{seg},{expr})"
    return expr


# voice isolation -------------------------------------------------------------

def voice_path(project: Project, mid: str) -> Path:
    return project.work / "voice" / f"{mid}.wav"


def isolate_voice(project: Project, m: dict, media_all: dict) -> tuple[Path, float]:
    """48 kHz copy of a clip's dialogue with music and background removed
    (Apple voice isolation). Cached in work/voice/. Returns (path, offset):
    camera time = file time + offset (non-zero when the clip uses a separate
    recorder's audio)."""
    out = voice_path(project, m["id"])
    src, offset = project.root / m["path"], 0.0
    sync = m.get("synced_audio")
    if sync and sync["media"] in media_all:
        src, offset = project.root / media_all[sync["media"]]["path"], sync["offset"]
    if out.exists() and out.stat().st_size > 0:
        return out, offset
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".in.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "48000", str(tmp)],
                   check=True, capture_output=True)
    try:
        run_helper("isolate", str(tmp), str(out))
    finally:
        tmp.unlink(missing_ok=True)
    return out, offset
