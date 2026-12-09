"""Beat edit: the music leads.

The cut is rebuilt as a run of shots that each last a fixed number of beats,
so every cut lands on the music and the pacing stays even. The original
sound is muted, except for the highlights: lines picked in the transcript,
which play in full (the music ducks under them) and are placed through the
edit at evenly spaced points, each starting on a beat.

Shots come from all the project's video, cut at its own scene changes (found
once on the small proxies and cached), so a shot never jumps mid-way and the
footage is used evenly from start to end.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import time
import uuid

from .project import Project

SHOT_BEATS = (1, 2, 4, 8)
EDGE = 0.2          # keep this far from a scene change
SCENE_T = 0.3       # ffmpeg scene score that counts as a new shot


# --- highlights (lines unmuted from the transcript) -------------------------------

def clean_highlights(items) -> list[dict]:
    out = []
    for h in items or []:
        try:
            s, e = float(h["s"]), float(h["e"])
        except (KeyError, TypeError, ValueError):
            continue
        if e - s < 0.15 or not h.get("media"):
            continue
        out.append({"id": h.get("id") or uuid.uuid4().hex[:8], "media": str(h["media"]),
                    "s": round(s, 3), "e": round(e, 3), "text": str(h.get("text") or "")[:300]})
    out.sort(key=lambda h: (h["media"], h["s"]))
    return out


def highlight_spans(highlights: list[dict], mid: str, a: float, b: float) -> list[tuple[float, float]]:
    """Source-time parts of [a, b] covered by highlights of media `mid`."""
    out = []
    for h in highlights or []:
        if h["media"] == mid and h["e"] > a and h["s"] < b:
            out.append((max(a, h["s"]), min(b, h["e"])))
    return out


# --- shots --------------------------------------------------------------------------

def scenes(project: Project, m: dict) -> list[float]:
    """Scene-change times of a video (cached)."""
    cache = project.work / "shots" / f"{m['id']}.json"
    got = project.read_json(cache)
    if got and got.get("path") == m["path"]:
        return got["cuts"]
    src = project.root / (m.get("proxy") or m["path"])
    from .ingest import low_priority
    r = subprocess.run(low_priority(["ffmpeg", "-v", "info", "-nostats", "-i", str(src), "-an",
                                     "-vf", f"scale=160:-2,select='gt(scene,{SCENE_T})',showinfo",
                                     "-f", "null", "-"]), capture_output=True, text=True)
    if r.returncode != 0:  # don't cache a failure as "no scene changes"
        raise RuntimeError(r.stderr[-500:] or "ffmpeg failed")
    cuts = sorted({round(float(x), 3) for x in re.findall(r"pts_time:([\d.]+)", r.stderr)})
    cache.parent.mkdir(parents=True, exist_ok=True)
    project.write_json(cache, {"path": m["path"], "cuts": cuts})
    return cuts


def shot_pool(project: Project, media: list[dict], avoid: list[dict], log=print) -> list[dict]:
    """Every usable shot (scene) of every video, in shooting order."""
    pool = []
    for m in media:
        dur = float(m.get("duration") or 0)
        if m.get("kind", "video") != "video" or dur < 1:
            continue
        try:
            cuts = scenes(project, m)
        except Exception as e:  # noqa: BLE001 - fall back to treating the file as one shot
            log(f"scene detection failed for {m['path']}: {e}")
            cuts = []
        edges = [0.0, *[c for c in cuts if 0.3 < c < dur - 0.3], dur]
        for a, b in zip(edges, edges[1:]):
            a2, b2 = a + (EDGE if a > 0 else 0.05), b - (EDGE if b < dur else 0.05)
            if b2 - a2 >= 0.4:
                pool.append({"media": m["id"], "a": a2, "b": b2, "dur": dur})
    # don't reuse the footage of a highlight as b-roll
    out = []
    for s in pool:
        spans = highlight_spans(avoid, s["media"], s["a"], s["b"])
        if not spans:
            out.append(s)
            continue
        cur = s["a"]
        for x, y in sorted(spans):
            if x - cur >= 0.4:
                out.append({**s, "a": cur, "b": x})
            cur = max(cur, y)
        if s["b"] - cur >= 0.4:
            out.append({**s, "a": cur})
    return out


def pick_shots(pool: list[dict], lengths: list[float]) -> list[tuple[str, float, float]]:
    """One window per slot, spread evenly through the footage: each slot gets
    the next scene long enough to hold it, taken from the scene's middle.
    Long scenes can give more than one window once every scene is used."""
    if not pool or not lengths:
        return []
    order = list(range(len(pool)))
    used: dict[int, list[tuple[float, float]]] = {}
    out = []
    n = len(lengths)
    for k, L in enumerate(lengths):
        start = int(round(k * len(pool) / n)) % len(pool)
        choice = None
        for rnd in range(2):
            for j in order[start:] + order[:start]:
                s = pool[j]
                free = s["b"] - s["a"]
                taken = used.get(j, [])
                if rnd == 0 and taken:
                    continue
                if free < L:
                    continue
                # a window not overlapping what this scene already gave
                cands = [s["a"] + (free - L) / 2] if not taken else \
                    [s["a"] + f * max(0.0, free - L) for f in (0.0, 1.0, 0.25, 0.75)]
                for a in cands:
                    a = max(s["a"], a)
                    b = min(s["b"], a + L)
                    if all(b <= x or a >= y for x, y in taken):
                        choice = (j, a, b)
                        break
                if choice:
                    break
            if choice:
                break
        if not choice:  # nothing long enough left: the longest scene's middle, run on to fill the beat
            j = max(range(len(pool)), key=lambda i: pool[i]["b"] - pool[i]["a"])
            s = pool[j]
            a = s["a"] + max(0.0, (s["b"] - s["a"] - L) / 2)
            a = max(0.0, min(a, s.get("dur", 1e9) - L))
            choice = (j, a, a + L)
        j, a, b = choice
        used.setdefault(j, []).append((a, b))
        out.append((pool[j]["media"], round(a, 3), round(b, 3)))
    return out


# --- the edit ------------------------------------------------------------------------

def timeline_grid(sound: dict, length: float) -> list[float]:
    from .music import beat_offset
    off = beat_offset(sound)
    g = [round(b - off, 3) for b in sound.get("beats") or [] if b - off > 0.05]
    if not g:
        return []
    g = [0.0, *g] if g[0] > 0.05 else g
    period = (g[-1] - g[0]) / max(1, len(g) - 1)
    while g[-1] < length + 0.01 and period > 0.1:  # the song may be shorter than the edit
        g.append(round(g[-1] + period, 3))
    return g


def edit_length(project: Project, sound: dict, highlights: list[dict]) -> float:
    from .music import music_span
    tgt = project.brief.get("target_length_s")
    track = sound.get("track") or {}
    tdur = float(track.get("duration") or 0)
    if tgt:
        L = float(tgt)
    elif tdur:
        L = min(tdur - float(sound.get("music_offset") or 0), 90.0)
    else:
        L = 60.0
    L = max(L, sum(h["e"] - h["s"] for h in highlights) * 1.4 + 4)
    if tdur:
        L = min(L, music_span(sound, 1e9, tdur)[2])
    return L


def build(project: Project, sound: dict, shot_beats: int = 4, log=print) -> dict:
    """Rebuild the rough cut as a beat edit. The talking edit is kept in
    work/roughcut_talk.json so it can be brought back."""
    if not sound.get("track") or not sound.get("beats"):
        raise ValueError("Pick a song first: the beat edit follows its beat.")
    shot_beats = shot_beats if shot_beats in SHOT_BEATS else 4
    media = project.read_json(project.media_index_path, []) or []
    mids = {m["id"]: m for m in media}
    hls = [h for h in clean_highlights(sound.get("highlights")) if h["media"] in mids]
    L = edit_length(project, sound, hls)
    grid = timeline_grid(sound, L)
    if len(grid) < shot_beats + 1:
        raise ValueError("The song is too short for a beat edit.")
    # keep the talking edit
    rc_old = project.read_json(project.roughcut_path)
    if rc_old and not rc_old.get("beat_edit"):
        project.write_json(project.work / "roughcut_talk.json", rc_old)
    if project.roughcut_path.exists():
        hist = project.work / "roughcut_history"
        hist.mkdir(parents=True, exist_ok=True)
        shutil.copy(project.roughcut_path, hist / f"{time.strftime('%Y%m%d-%H%M%S')}.json")
    words_of = {}
    for h in hls:
        if h["media"] not in words_of:
            words_of[h["media"]] = (project.read_json(project.transcript_path(h["media"])) or {}).get("words") or []
    end_i = max(i for i, t in enumerate(grid) if t <= L + 0.01)
    # how many beats each highlight needs (rounded up to whole beats; a little lead-in)
    LEAD = 0.12
    need = []
    for h in hls:
        d = h["e"] - h["s"] + LEAD + 0.25
        need.append(d)
    hl_beats_est = [max(1, math.ceil(d / ((grid[-1] - grid[0]) / max(1, len(grid) - 1)))) for d in need]
    free_beats = max(0, end_i - sum(hl_beats_est))
    gaps = len(hls) + 1
    per_gap = max(shot_beats, (free_beats // gaps) // shot_beats * shot_beats) if hls else end_i
    slots = []  # (kind, index into hls or None, i0, i1) on the grid
    i = 0
    for k in range(gaps):
        target = i + per_gap if k < gaps - 1 else end_i
        while i + shot_beats <= target and i + shot_beats <= end_i:
            slots.append(("beat", None, i, i + shot_beats))
            i += shot_beats
        if k < len(hls):
            h = hls[k]
            j = i + 1
            while j < len(grid) - 1 and grid[j] - grid[i] < need[k]:
                j += 1
            slots.append(("highlight", k, i, j))
            i = j
    if i < end_i:  # fill to the end
        slots.append(("beat", None, i, end_i))
    broll_len = [grid[b] - grid[a] for kind, _, a, b in slots if kind == "beat"]
    pool = shot_pool(project, media, hls, log=log)
    shots = iter(pick_shots(pool, broll_len))
    clips = []
    for n, (kind, k, a, b) in enumerate(slots):
        L_s = round(grid[b] - grid[a], 3)
        if kind == "highlight":
            h = hls[k]
            m = mids[h["media"]]
            s0 = max(0.0, h["s"] - LEAD)
            s1 = min(float(m.get("duration") or 1e9), s0 + L_s)
            ws = [dict(w) for w in words_of.get(h["media"], []) if w["s"] >= h["s"] - 0.05 and w["e"] <= h["e"] + 0.05]
            clips.append({"id": f"h{n:03d}", "media": h["media"], "kind": "highlight", "question_id": None,
                          "objectives": [], "enabled": True, "start": s0, "end": s1, "highlight": h["id"],
                          "text": h["text"] or " ".join(w["w"] for w in ws), "words": ws,
                          "pieces": [[round(s0, 3), round(s1, 3)]]})
        else:
            mid, s0, s1 = next(shots, (None, 0, 0))
            if not mid:
                continue
            clips.append({"id": f"b{n:03d}", "media": mid, "kind": "beat", "question_id": None, "objectives": [],
                          "enabled": True, "start": s0, "end": s1, "text": "", "words": [],
                          "pieces": [[s0, s1]]})
    rc = {"version": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "order": "beat", "beat_edit": True,
          "questions": [], "objectives": [], "settings": (rc_old or {}).get("settings") or project.brief.get("rough_cut") or {},
          "target_length_s": L, "approved": False, "shot_beats": shot_beats, "clips": clips}
    project.write_json(project.roughcut_path, rc)
    log(f"beat edit: {len(clips)} shots, {len(hls)} highlights, {grid[end_i]:.1f}s")
    return rc


def restore_talk(project: Project) -> dict | None:
    rc = project.read_json(project.work / "roughcut_talk.json")
    if rc:
        project.write_json(project.roughcut_path, rc)
    return rc


def lines(project: Project) -> list[dict]:
    """Every spoken sentence in the project, for picking lines to unmute."""
    from .edit import sentences
    out = []
    for m in project.read_json(project.media_index_path, []) or []:
        tr = project.read_json(project.transcript_path(m["id"])) or {}
        from .parse import HARD_FILLERS, norm
        words = [w for w in tr.get("words") or [] if norm(w.get("w") or "") not in HARD_FILLERS]
        for a, b in sentences(words):
            ws = [w for w in words[a:b] if (w.get("w") or "").strip()]
            if len(ws) < 2:
                continue
            out.append({"media": m["id"], "file": m["path"].split("/")[-1], "s": round(ws[0]["s"], 3),
                        "e": round(ws[-1]["e"], 3), "text": " ".join(w["w"].strip() for w in ws)})
    return out
