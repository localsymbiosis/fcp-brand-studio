"""Jams: live recordings whose own sound is the music.

One long recording becomes several short clips for socials. Each part is a
stretch of the recording played straight through (the sound is never cut),
starting and ending on a musical phrase. obCINE ranks the stretches by how
much is going on (loudness, energy, a build) and suggests the best few; you
tick the ones to export.

For vertical exports you choose who stays in frame: obCINE groups the people
it sees by where they stand, and the crop follows one player, cuts between
players on the bar, pans between them, or shows the whole frame.
"""
from __future__ import annotations

import time

import numpy as np

from .project import Project

PART_LENGTHS = (15, 30, 45, 60, 90, 120)
CAMERAS = ("auto", "follow", "cut", "pan", "wide")
FADE_IN, FADE_OUT = 0.06, 1.2
VERSION = 1


def jam_path(p: Project):
    return p.work / "jam.json"


def load(p: Project) -> dict:
    return p.read_json(jam_path(p)) or {"version": VERSION, "length": 30, "parts": [], "media": {}, "open": None}


def save(p: Project, d: dict) -> dict:
    p.write_json(jam_path(p), d)
    return d


def fmt(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


# --- listening --------------------------------------------------------------------

def listen(p: Project, m: dict, log=print) -> dict:
    """Beat grid, energy and sections of a recording's own sound (cached)."""
    from . import music, musicmap
    cache = p.work / "jam" / f"{m['id']}.audio.json"
    got = p.read_json(cache)
    if got and got.get("path") == m["path"] and got.get("v") == VERSION:
        return got
    wav = p.root / (m.get("wav") or m["path"])
    y = music.load_audio(wav, musicmap.SR)
    if len(y) < musicmap.SR:  # under a second: nothing to find
        return {"v": VERSION, "path": m["path"], "bpm": 0, "beats": [], "energy": [], "sections": [], "phase": 0,
                "quiet": [], "duration": len(y) / musicmap.SR}
    bt = music.beat_times(wav)
    out = {"v": VERSION, "path": m["path"], "bpm": bt["bpm"], "beats": bt["beats"],
           "duration": float(m.get("duration") or len(y) / musicmap.SR)}
    if len(bt["beats"]) >= 16:
        mm = musicmap.analyse(y, bt["beats"], musicmap.SR)
        out.update(energy=mm["energy"], sections=mm["sections"], phase=mm["downbeat_phase"], quiet=mm["quiet"])
    else:  # no steady beat (ambient, a free intro): loudness every half second instead
        hop = musicmap.SR // 2
        n = max(1, len(y) // hop)
        rms = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
        db = 20 * np.log10(rms)
        e = np.clip((db - np.percentile(db, 5)) / max(1e-6, np.percentile(db, 95) - np.percentile(db, 5)), 0, 1)
        out.update(beats=[round(i * 0.5, 3) for i in range(n)], energy=[round(float(x), 3) for x in e],
                   sections=[], phase=0, quiet=[], bpm=0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    p.write_json(cache, out)
    log(f"jam: {m['path']} {out['bpm']:.0f} BPM, {len(out['beats'])} beats")
    return out


# --- finding the best parts ----------------------------------------------------------

def windows(a: dict, length: float) -> list[dict]:
    """Every phrase-aligned stretch of about `length` seconds, scored."""
    beats, en = a["beats"], np.asarray(a.get("energy") or [], float)
    nb = min(len(beats), len(en))
    if nb < 4:
        return []
    phase = int(a.get("phase") or 0)
    step = 16 if a.get("bpm") else 10          # 4 bars, or 5 s without a beat
    starts = set(range(phase, nb, step)) | {s.get("i", 0) for s in a.get("sections") or []}
    top = float(np.percentile(en[:nb], 90)) or 1.0
    out = []
    for i in sorted(starts):
        t0 = beats[i]
        # end on a whole number of bars (a phrase end when it's close), near the wanted length
        js = [j for j in range(i + 4, nb) if abs(beats[j] - t0 - length) <= length * 0.15 + 0.01]
        if not js:
            continue
        pref = [j for j in js if (j - i) % (step // 2 or 1) == 0] or js
        j = min(pref, key=lambda k: abs(beats[k] - t0 - length))
        seg = en[i:j]
        lift = float(seg[-max(1, len(seg) // 4):].mean() - seg[: max(1, len(seg) // 4)].mean())
        quiet = sum(1 for q in a.get("quiet") or [] if i <= q < j) / max(1, j - i)
        score = float(seg.mean()) / top + 0.25 * max(0.0, lift) + 0.1 * float(seg.max()) - 0.5 * quiet
        out.append({"i": i, "j": j, "s": round(max(0.0, t0 - 0.04), 3), "e": round(beats[j], 3),
                    "score": round(score, 4)})
    return out


def find_parts(p: Project, length: float = 30, n: int = 5, log=print) -> dict:
    """Suggest the best `n` parts of every recording, keeping what you already
    ticked or adjusted."""
    media = [m for m in p.read_json(p.media_index_path, []) or [] if m.get("kind") == "video"
             and (m.get("wav") or m.get("has_audio", True))]
    d = load(p)
    keep = [x for x in d["parts"] if x.get("custom") or x.get("exported")]
    cands = []
    for m in media:
        a = listen(p, m, log=log)
        subjects(p, m, log=log)
        for w in windows(a, length):
            cands.append({**w, "media": m["id"], "file": m["path"].split("/")[-1]})
    cands.sort(key=lambda w: -w["score"])
    picked: list[dict] = []
    for w in cands:
        if len(picked) >= n:
            break
        clash = any(x["media"] == w["media"] and min(x["e"], w["e"]) - max(x["s"], w["s"]) > 0.25 * length
                    for x in picked + keep)
        if not clash:
            picked.append(w)
    picked.sort(key=lambda w: (w["media"], w["s"]))
    old = {(x["media"], round(x["s"], 1)): x for x in d["parts"]}
    parts = list(keep)
    for k, w in enumerate(picked):
        prev = old.get((w["media"], round(w["s"], 1))) or {}
        parts.append({"id": prev.get("id") or f"part{int(time.time() * 1000) % 10**8:08d}{k}",
                      "media": w["media"], "file": w["file"], "s": w["s"], "e": w["e"], "score": w["score"],
                      "selected": prev.get("selected", True), "frame": prev.get("frame") or {"camera": "auto"}})
    parts.sort(key=lambda x: (x["media"], x["s"]))
    rank = sorted(parts, key=lambda x: -x.get("score", 0))
    for x in parts:
        x["rank"] = rank.index(x) + 1
    d.update(parts=parts, length=length)
    save(p, d)
    ensure_open(p)
    d = load(p)
    log(f"jam: {len(parts)} parts of about {length:.0f}s")
    return d


def add_part(p: Project, media: str, at: float, length: float) -> dict:
    """A part of your own, starting at the nearest downbeat to `at`."""
    d = load(p)
    m = next(m for m in p.read_json(p.media_index_path, []) if m["id"] == media)
    a = listen(p, m)
    beats, phase = a["beats"], int(a.get("phase") or 0)
    dur = float(m.get("duration") or a.get("duration") or at + length)
    at = max(0.0, min(at, dur - 1.0))
    downs = [b for b in beats[phase::4] or beats if b <= dur - 1.0] or [at]
    s = min(downs, key=lambda b: abs(b - at))
    e = min(dur, s + length)
    if a.get("bpm"):
        ends = [b for b in beats if s + 2 < b <= dur]
        e = min(ends, key=lambda b: abs(b - (s + length))) if ends else e
    if e - s < 1:
        raise ValueError("That's too close to the end of the recording for a part.")
    part = {"id": f"part{int(time.time() * 1000) % 10**8:08d}c", "media": media, "file": m["path"].split("/")[-1],
            "s": round(max(0.0, s - 0.04), 3), "e": round(e, 3), "score": 0, "selected": True, "custom": True,
            "frame": {"camera": "auto"}}
    d["parts"] = sorted(d["parts"] + [part], key=lambda x: (x["media"], x["s"]))
    save(p, d)
    return part


# --- who's in frame ------------------------------------------------------------------

def _merge(boxes: list[dict]) -> list[dict]:
    """One box per person in a frame: the detector sometimes doubles one up."""
    out: list[dict] = []
    for b in sorted(boxes, key=lambda b: -b["w"] * b["h"]):
        cx = b["x"] + b["w"] / 2
        if any(abs(cx - (o["x"] + o["w"] / 2)) < max(0.06, 0.5 * min(b["w"], o["w"])) for o in out):
            continue
        out.append(b)
    return out


def cluster(frames: list[dict], min_share: float = 0.15) -> list[dict]:
    """Group people by where they stand across the whole clip (players in a
    jam mostly stay put), so the same person keeps the same id."""
    pts = []
    for f in frames:
        boxes = [b for b in f.get("boxes") or [] if b["kind"] == "person" and b.get("c", 1) >= 0.3]
        if not boxes:
            boxes = [b for b in f.get("boxes") or [] if b["kind"] == "face" and b.get("c", 1) >= 0.4]
            boxes = [dict(b, y=max(0.0, b["y"] - b["h"] * 3), h=b["h"] * 6, w=b["w"] * 3, x=b["x"] - b["w"])
                     for b in boxes]  # a face alone: guess the body around it
        for b in _merge(boxes):
            pts.append((b["x"] + b["w"] / 2, b))
    if not frames or not pts:
        return []
    bins = np.zeros(101)
    for x, _ in pts:
        bins[int(round(min(1, max(0, x)) * 100))] += 1
    k = np.exp(-0.5 * (np.arange(-8, 9) / 3.0) ** 2)
    sm = np.convolve(bins, k / k.sum(), "same")
    peaks = [i for i in range(1, 100) if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]]
    peaks.sort(key=lambda i: -sm[i])
    chosen: list[int] = []
    for i in peaks:
        if all(abs(i - j) >= 10 for j in chosen):
            chosen.append(i)
    out = []
    for i in sorted(chosen):
        mem = [b for x, b in pts if abs(x - i / 100) < 0.08]
        share = len(mem) / len(frames)
        if share < min_share:
            continue
        med = lambda key: float(np.median([b[key] for b in mem]))  # noqa: E731
        t_best = max((f for f in frames if any(abs(b["x"] + b["w"] / 2 - i / 100) < 0.08 for b in f.get("boxes") or [])),
                     key=lambda f: len(f.get("boxes") or []), default=frames[0])["t"]
        out.append({"x": round(med("x") + med("w") / 2, 4), "y": round(med("y"), 4), "w": round(med("w"), 4),
                    "h": round(med("h"), 4), "share": round(min(1.0, share), 3), "t": t_best})
    for k2, s in enumerate(out):
        s["id"] = f"s{k2 + 1}"
        s["name"] = ("Left", "Right")[k2] if len(out) == 2 else \
            ("Left", "Middle", "Right")[k2] if len(out) == 3 else f"Player {k2 + 1}"
        if len(out) == 1:
            s["name"] = "Player"
    return out


def subjects(p: Project, m: dict, log=print) -> dict:
    """Every person box per half second (from Apple Vision, cached) and the
    players found in them."""
    cache = p.work / "jam" / f"{m['id']}.subjects.json"
    got = p.read_json(cache)
    if got and got.get("path") == m["path"]:
        return got
    from . import analyze
    frames = []
    if analyze.capabilities().get("subjects") and m.get("proxy"):
        try:
            res = analyze.run_helper("subjects", str(p.root / m["proxy"]), "0.5")
            frames = [{"t": f["t"], "boxes": [b for b in f.get("boxes") or [] if b["kind"] in ("person", "face")]}
                      for f in res.get("frames") or []]
        except Exception as e:  # noqa: BLE001 - frame by the centre without it
            log(f"jam subjects {m['path']}: {e}")
    out = {"path": m["path"], "frames": frames, "players": cluster(frames)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    p.write_json(cache, out)
    return out


def track(sub: dict, player: dict, t0: float, t1: float) -> tuple[list[float], list[float | None]]:
    """Where one player is over [t0, t1]: the person box nearest their spot
    (a face when no body was found), on every sampled frame of the stretch."""
    ts, xs = [], []
    for f in sub.get("frames") or []:
        if not (t0 - 0.5 <= f["t"] <= t1 + 0.5):
            continue
        best = None
        boxes = f.get("boxes") or []
        kind = "person" if any(b["kind"] == "person" for b in boxes) else "face"
        for b in boxes:
            if b["kind"] != kind:
                continue
            cx = b["x"] + b["w"] / 2
            if abs(cx - player["x"]) < 0.12 and (best is None or abs(cx - player["x"]) < abs(best - player["x"])):
                best = cx
        ts.append(f["t"])
        xs.append(best)
    if not ts:
        return [t0, t1], [player["x"], player["x"]]
    if all(x is None for x in xs):  # never matched here: hold their usual spot
        xs = [player["x"]] * len(ts)
    return ts, xs


def frame_keys(p: Project, m: dict, t0: float, t1: float, crop_w: float, frame: dict) -> dict:
    """Crop path for a part: {"keys": [[t, x], ...]} or {"wide": True}."""
    from .analyze import camera_path
    sub = subjects(p, m)
    players = {s["id"]: s for s in sub.get("players") or []}
    pick = [players[i] for i in frame.get("subjects") or [] if i in players] or list(players.values())
    cam = frame.get("camera") or "auto"
    if cam == "wide":
        return {"wide": True, "keys": []}
    if not pick:
        return {"keys": camera_path(None, t0, t1, crop_w)}
    if cam == "auto":
        span = max(s["x"] + s["w"] / 2 for s in pick) - min(s["x"] - s["w"] / 2 for s in pick)
        cam = "follow" if len(pick) == 1 or span <= crop_w * 0.95 else "cut"
    if cam == "follow" or len(pick) == 1:
        tracks = [track(sub, s, t0, t1) for s in pick]  # all on the same frame times
        ts = max(tracks, key=lambda tr: len(tr[0]))[0]
        xs = []
        for k in range(len(ts)):  # the middle of everyone picked
            vals = [tr[1][k] if len(tr[1]) == len(ts) else tr[1][0] for tr in tracks]
            vals = [v for v in vals if v is not None]
            xs.append(sum(vals) / len(vals) if vals else None)
        return {"keys": camera_path({"t": ts, "x": xs}, t0, t1, crop_w)}
    # cut or pan between the players, changing on the bar
    a = listen(p, m)
    beats, phase = a["beats"], int(a.get("phase") or 0)
    every = max(1, int(frame.get("every") or 4))
    if a.get("bpm"):
        marks = [b for b in beats[phase::4 * every] if t0 + 1.0 < b < t1 - 1.0]
    else:
        marks = list(np.arange(t0 + 6.0, t1 - 1.0, 6.0))
    edges = [t0, *marks, t1]
    keys: list[list[float]] = []
    lo, hi = crop_w / 2, 1 - crop_w / 2
    for k, (a0, a1) in enumerate(zip(edges, edges[1:])):
        s = pick[k % len(pick)]
        ts, xs = track(sub, s, a0, a1)
        seg = camera_path({"t": ts, "x": xs}, a0, a1, crop_w)
        if cam == "pan" and keys:
            ease = min(0.8, (a1 - a0) / 3)
            seg = [[round(a0 + ease, 3), seg[0][1]], *[q for q in seg if q[0] > a0 + ease]] or seg
        elif keys:  # a cut: hold the last framing to the mark, then jump
            keys[-1] = [round(a0 - 0.001, 3), keys[-1][1]]
        keys += [[q[0], min(hi, max(lo, q[1]))] for q in seg]
    return {"keys": keys}


# --- parts as edits --------------------------------------------------------------------

def part_cut(p: Project, part: dict) -> dict:
    """The rough cut of one part: the recording straight through, its own sound."""
    return {"version": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "order": "jam", "jam": part["id"],
            "questions": [], "objectives": [], "settings": {}, "approved": False,
            "clips": [{"id": part["id"], "media": part["media"], "kind": "jam", "question_id": None,
                       "objectives": [], "enabled": True, "start": part["s"], "end": part["e"],
                       "text": f"{part.get('file', '')} {fmt(part['s'])}–{fmt(part['e'])}", "words": [],
                       "pieces": _pieces(part), "frame": part.get("frame") or {"camera": "auto"}}]}


def _pieces(part: dict) -> list[list[float]]:
    """The stretches of a part that play: all of it, unless you cut bits out in the editor."""
    ps = [[float(a), float(b)] for a, b in part.get("pieces") or [] if part["s"] - 0.01 <= a < b <= part["e"] + 0.01]
    return ps or [[part["s"], part["e"]]]


def open_part(p: Project, part_id: str) -> dict:
    rc = p.read_json(p.roughcut_path)
    if rc and rc.get("jam"):
        sync_from_cut(p, rc)
    d = load(p)
    part = next(x for x in d["parts"] if x["id"] == part_id)
    rc = part_cut(p, part)
    p.write_json(p.roughcut_path, rc)
    d["open"] = part_id
    save(p, d)
    return rc


def sync_from_cut(p: Project, rc: dict, d: dict | None = None) -> None:
    """Trims and framing made in the editor go back to the part."""
    d = d or load(p)
    for part in d["parts"]:
        if part["id"] == rc.get("jam"):
            c = next((c for c in rc["clips"] if c.get("enabled")), None)
            if c and c.get("pieces"):
                part["s"], part["e"] = round(c["pieces"][0][0], 3), round(c["pieces"][-1][1], 3)
                part["pieces"] = [[round(a, 3), round(b, 3)] for a, b in c["pieces"]] if len(c["pieces"]) > 1 else []
                part["frame"] = c.get("frame") or part.get("frame") or {"camera": "auto"}
    save(p, d)


def update_part(p: Project, part_id: str, data: dict) -> dict:
    d = load(p)
    part = next(x for x in d["parts"] if x["id"] == part_id)
    for k in ("selected", "s", "e"):
        if k in data:
            part[k] = data[k] if k == "selected" else round(float(data[k]), 3)
    if "s" in data or "e" in data:
        part["pieces"] = []
    if "frame" in data:
        f = dict(part.get("frame") or {})
        f.update({k: v for k, v in data["frame"].items() if k in ("camera", "subjects", "every")})
        if f.get("camera") not in CAMERAS:
            f["camera"] = "auto"
        part["frame"] = f
    if part["e"] - part["s"] < 1:
        raise ValueError("A part needs at least a second.")
    part["custom"] = part.get("custom") or any(k in data for k in ("s", "e"))
    save(p, d)
    if d.get("open") == part_id:  # keep the open edit in step
        p.write_json(p.roughcut_path, part_cut(p, part))
    return part


def remove_part(p: Project, part_id: str) -> dict:
    d = load(p)
    d["parts"] = [x for x in d["parts"] if x["id"] != part_id]
    save(p, d)
    ensure_open(p)
    return load(p)


def ensure_open(p: Project) -> None:
    """If the part in the editor is gone, open the best one left (or empty the cut)."""
    d = load(p)
    if any(x["id"] == d.get("open") for x in d["parts"]):
        return
    if d["parts"]:
        best = min(d["parts"], key=lambda x: x.get("rank", 99))
        d["open"] = best["id"]
        p.write_json(p.roughcut_path, part_cut(p, best))
    else:
        d["open"] = None
        p.write_json(p.roughcut_path, {**part_cut(p, {"id": "none", "media": "", "s": 0, "e": 0}), "clips": []})
    save(p, d)


def export_parts(p: Project, style: dict, opts: dict, ids: list[str] | None = None, progress=None,
                 log=print) -> list[dict]:
    """Render each ticked part as its own file, one after another."""
    from . import render
    d = load(p)
    rc0 = p.read_json(p.roughcut_path)
    if rc0 and rc0.get("jam"):  # the editor's latest trims count
        sync_from_cut(p, rc0, d)
        d = load(p)
    todo = [x for x in d["parts"] if (x["id"] in ids if ids else x.get("selected"))]
    if not todo:
        raise ValueError("Tick at least one part to export.")
    title = p.brief.get("title") or p.root.name
    done = []
    try:
        for k, part in enumerate(todo):
            # rendered from its own cut: the open edit in roughcut.json is never touched
            name = f"{title} - part {k + 1} ({fmt(part['s']).replace(':', '.')}-{fmt(part['e']).replace(':', '.')})"
            prog = (lambda f, k=k: progress((k + f) / len(todo))) if progress else None
            out = render.render_final(p, style, {**opts, "name": name}, progress=prog, log=log, rc=part_cut(p, part))
            part["exported"] = out.name
            done.append({"id": part["id"], "file": out.name, "path": str(out)})
            log(f"jam: exported {out.name}")
    finally:
        cur = load(p)
        names = {x["id"]: x["file"] for x in done}
        for x in cur["parts"]:
            if x["id"] in names:
                x["exported"] = names[x["id"]]
        save(p, cur)
    return done
