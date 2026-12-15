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

import numpy as np

from .project import Project

SHOT_BEATS = (1, 2, 4, 8)  # fixed lengths; 0 = follow the music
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


def pick_shots(pool: list[dict], slots: list[dict], looks=None) -> list[tuple[str, float, float]]:
    """One window per slot. Story order is kept (slot k draws from about k/n
    of the way through the footage); within that reach the pick is the sharpest
    window with no black or faded frames, whose motion matches the music's
    energy at that point, that doesn't look like the shot before it."""
    if not pool or not slots:
        return []
    tot = sum(s["b"] - s["a"] for s in pool) or 1.0
    acc, pos = 0.0, []
    for s in pool:
        pos.append((acc + (s["b"] - s["a"]) / 2) / tot)
        acc += s["b"] - s["a"]
    used: dict[int, list[tuple[float, float]]] = {}
    out: list[tuple[str, float, float]] = []
    n = len(slots)
    prev = None  # (media, a, b)
    for k, sl in enumerate(slots):
        L, want = sl["len"], sl.get("energy")
        target = (k + 0.5) / n
        best, choice = -1e9, None
        for reach, relax in ((0.12, False), (0.3, False), (1.1, False), (1.1, True)):
            for j, s in enumerate(pool):
                if abs(pos[j] - target) > reach or s["b"] - s["a"] < L:
                    continue
                taken = used.get(j, [])
                if relax:  # every window is used: reuse the least-seen part
                    w = None
                    best_o = 1e9
                    for f in np.linspace(0, 1, 9):
                        a0 = s["a"] + f * (s["b"] - s["a"] - L)
                        o = sum(max(0.0, min(a0 + L, y) - max(a0, x)) for x, y in taken)
                        if o < best_o:
                            best_o, w = o, (a0, a0 + L)
                    sc = -best_o / L - 0.3 * len(taken)
                    if looks is not None and looks.has(s["media"]):
                        q, _, bad = looks.window(s["media"], *w)
                        sc += q - 3 * bad
                    if prev and prev[0] == s["media"] and abs(w[0] - prev[1]) < 1:
                        sc -= 2
                    if sc > best:
                        best, choice = sc, (j, w[0], w[1])
                    continue
                if looks is not None and looks.has(s["media"]):
                    w = looks.best_window(s["media"], s["a"], s["b"], L, want, taken)
                    if not w:
                        continue
                    q, m, bad = looks.window(s["media"], *w)
                    sc = q - 3 * bad - (abs(m - want) * 0.6 if want is not None else 0)
                else:
                    free = s["b"] - s["a"]
                    cands = [s["a"] + (free - L) / 2] if not taken else \
                        [s["a"] + f * (free - L) for f in (0.0, 1.0, 0.25, 0.75)]
                    w = next(((a, a + L) for a in cands if all(a + L <= x or a >= y for x, y in taken)), None)
                    if not w:
                        continue
                    sc = 0.5
                sc -= 1.2 * abs(pos[j] - target)
                if taken:
                    sc -= 0.5
                if prev:
                    if prev[0] == s["media"] and abs(w[0] - prev[2]) < 4:
                        sc -= 0.6  # would read as a jump cut
                    if looks is not None:
                        c0, c1 = looks.color(prev[0], prev[1]), looks.color(s["media"], w[0])
                        if c0 is not None and c1 is not None and float(np.abs(c0 - c1).mean()) < 0.05:
                            sc -= 0.3  # looks just like the last shot
                if sc > best:
                    best, choice = sc, (j, w[0], w[1])
            if choice and (best > -1.5 or relax):
                break
        if not choice:  # nothing long enough: the longest scene's middle, run on to fill the beat
            j = max(range(len(pool)), key=lambda i: pool[i]["b"] - pool[i]["a"])
            s = pool[j]
            a = s["a"] + max(0.0, (s["b"] - s["a"] - L) / 2)
            a = max(0.0, min(a, s.get("dur", 1e9) - L))
            choice = (j, a, a + L)
        j, a, b = choice
        used.setdefault(j, []).append((a, b))
        prev = (pool[j]["media"], a, b)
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


class Song:
    """The music map seen from the edit's timeline grid."""

    def __init__(self, grid: list[float], sound: dict, mm: dict | None):
        from .music import beat_offset
        self.grid, self.mm = grid, mm
        off = beat_offset(sound)
        beats = np.array((mm or {}).get("beats") or sound.get("beats") or [0.0])
        self.bi = [int(np.argmin(np.abs(beats - (g + off)))) if abs(float(np.min(np.abs(beats - (g + off))))) < 0.1
                   else None for g in grid]
        period = (grid[-1] - grid[0]) / max(1, len(grid) - 1)
        self.period = period
        self.phase = (mm or {}).get("downbeat_phase", 0)
        self.energy = (mm or {}).get("energy") or []
        self.secs = (mm or {}).get("sections") or []
        self.accents = set((mm or {}).get("accents") or [])
        self.quiet = set((mm or {}).get("quiet") or [])
        # grid index of the first downbeat, to count bars for beats past the song
        self.first_db = next((i for i, b in enumerate(self.bi) if b is not None and (b - self.phase) % 4 == 0), 0)

    def downbeat(self, i: int) -> bool:
        b = self.bi[i] if i < len(self.bi) else None
        if b is None:
            return (i - self.first_db) % 4 == 0
        return (b - self.phase) % 4 == 0

    def phrase(self, i: int) -> bool:  # start of a 4-bar phrase
        b = self.bi[i] if i < len(self.bi) else None
        return ((b - self.phase) if b is not None else (i - self.first_db)) % 16 == 0

    def _b(self, i: int):
        """Song beat index at grid index i (nearest known one)."""
        for d in range(0, 8):
            for k in (i + d, i - d):
                if 0 <= k < len(self.bi) and self.bi[k] is not None:
                    return self.bi[k] + (i - k) if k < i else self.bi[k]
        return None

    def section(self, i: int) -> dict:
        b = self._b(i)
        if b is None or not self.secs:
            return self.secs[-1] if self.secs and i > 0 else {"i": 0, "j": 10 ** 9, "energy": 0.5, "level": "mid",
                                                               "lift": 0.0}
        for s in self.secs:
            if s["i"] <= b < s["j"]:
                return s
        return self.secs[-1]

    def pause(self, i: int) -> bool:
        """Is grid index i a pause in the song (a beat far quieter than its neighbours)?"""
        b = self.bi[i] if 0 <= i < len(self.bi) else None
        return b is not None and b in self.quiet

    def section_start(self, i: int) -> bool:
        b = self.bi[i] if i < len(self.bi) else None
        return b is not None and any(s["i"] == b for s in self.secs[1:])

    def e(self, i: int, j: int) -> float:
        bs = [self.bi[k] for k in range(i, min(j, len(self.bi))) if self.bi[k] is not None]
        vals = [self.energy[b] for b in bs if b < len(self.energy)]
        return float(np.mean(vals)) if vals else 0.5


def shot_beats_for(sec: dict, period: float, style: str) -> int:
    """How many beats a shot lasts in a section: long in quiet parts, quick in loud ones."""
    lv, en = sec.get("level", "mid"), float(sec.get("energy", 0.5))
    n = 2 if (lv == "high" or en > 0.72) else 8 if (lv == "low" and en < 0.35) else 4
    if style == "calm":
        n *= 2
    elif style == "dynamic":
        n = max(1, n // 2)
    while n * period < 0.45:
        n *= 2
    while n * period > 6.5 and n > 1:
        n //= 2
    return n


def fill(song: Song, i0: int, i1: int, fixed: int, style: str) -> list[tuple[int, int]]:
    """Shots (grid index ranges) for the b-roll run [i0, i1): a new shot at
    every section change, cuts on downbeats, an even length per section, and
    quicker cuts in the last bar before the song lifts."""
    out: list[tuple[int, int]] = []
    i = i0
    while i < i1:
        sec = song.section(i)
        # the end of this section on the grid
        j_end = i + 1
        while j_end < i1 and not song.section_start(j_end):
            j_end += 1
        n = fixed or shot_beats_for(sec, song.period, style)
        # first shot runs to the next downbeat so the rest land on the "one"
        lead = i
        if n >= 4 and not song.downbeat(i):
            k = i + 1
            while k < j_end and not song.downbeat(k):
                k += 1
            if k - i >= 2:
                out.append((i, k))
                lead = k
            elif out:
                a, _ = out.pop()
                out.append((a, k))
                lead = k
            i = k  # a one-beat pickup with nothing before it: the first shot takes it (lead stays)
        # a phrase rhythm instead of a metronome: in loud parts each 4-bar phrase
        # opens on a longer hold, then cuts on the beat pair, with a quick
        # fill in its last bar; quiet parts keep their long, even shots
        pattern = [n]
        if not fixed and n <= 2 and sec.get("level") == "high":
            pattern = [4, 2, 2, 2, 2, 1, 1, 2] if n == 2 else [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2]
            while sum(pattern) * song.period > 0 and min(pattern) * song.period < 0.4:
                pattern = [x * 2 for x in pattern]
        pi = 0
        while i < j_end:
            step = pattern[pi % len(pattern)]
            if len(pattern) > 1 and song.phrase(i):
                pi, step = 0, pattern[0]
            pi += 1
            k = min(i + step, j_end)
            if j_end - k and j_end - k < max(1, min(pattern) // 2 if len(pattern) > 1 else n // 2):
                k = j_end  # a short leftover joins this shot
            out.append((lead, k))
            i = lead = k
        # build-up: the last bar before a lift is cut twice as fast
        if not fixed and j_end < i1 and song.section(j_end).get("lift", 0) > 0.15 and out:
            a, b = out[-1]
            bar_start = max(a, b - 4)
            if b - bar_start >= 2:
                out.pop()
                if bar_start > a:
                    out.append((a, bar_start))
                half = max(1, (b - bar_start) // 2)
                cur = bar_start
                while cur < b:
                    out.append((cur, min(b, cur + half)))
                    cur += half
    return hold_pauses(song, [x for x in out if x[1] > x[0]], i1)


def hold_pauses(song: Song, shots: list[tuple[int, int]], i1: int) -> list[tuple[int, int]]:
    """No cut lands in a pause of the song: the shot playing when the music
    drops out holds through the silence, and the next cut waits for the first
    beat where the music comes back."""
    if not song.quiet or len(shots) < 2:
        return shots
    out = [shots[0]]
    for a, b in shots[1:]:
        pa, pb = out[-1]
        if b <= pb:  # swallowed by a held shot
            continue
        c = max(a, pb)
        while c < i1 and song.pause(c):
            c += 1
        if c >= b:  # this whole shot sits in the pause: the held shot runs over it
            out[-1] = (pa, b)
            continue
        out[-1] = (pa, c)
        out.append((c, b))
    return out


def choose_end(song: Song, L: float) -> int:
    """End on a phrase (or the song's own end) near the wanted length."""
    g = song.grid
    cands = [i for i in range(len(g)) if g[i] <= L * 1.12 and (song.phrase(i) or song.section_start(i))
             and g[i] >= L * 0.8]
    if cands:
        return min(cands, key=lambda i: abs(g[i] - L))
    return max(i for i, t in enumerate(g) if t <= L + 0.01)


def beat_fx(song: Song, slots: list[tuple], look_tr: str, beat_fx_on: bool, style: str) -> list[dict]:
    """What happens at each cut and during each shot: a flash or punch where
    the song lifts, a fade up from black where it drops away, a zoom pulse on
    the downbeats and accents of loud parts, and a slow drift on long shots."""
    out = []
    drift = 1
    for n, (kind, _, a, b) in enumerate(slots):
        fx: dict = {}
        if beat_fx_on and n:
            sec = song.section(a)
            if song.section_start(a):
                lift = sec.get("lift", 0)
                if look_tr not in ("auto", "cut"):
                    fx["trans"] = look_tr
                elif look_tr == "auto":
                    fx["cut"] = ("flash" if style != "calm" else "punch") if lift > 0.15 else \
                        "dip" if lift < -0.15 else "punch"
            elif kind == "beat" and sec.get("level") == "high" and song.phrase(a) and style != "calm":
                fx["cut"] = "punch"
            if kind == "beat" and (sec.get("level") == "high" or style == "dynamic"):
                pulses = []
                for k in range(a + 1, b):
                    bi = song.bi[k] if k < len(song.bi) else None
                    # a held shot in a loud part breathes with the beat
                    if song.pause(k):
                        continue  # no pulse on a silence
                    if song.downbeat(k) or (b - a >= 4 and song.period >= 0.45) or \
                            (bi is not None and bi in song.accents):
                        pulses.append(round(song.grid[k] - song.grid[a], 3))
                if pulses:
                    fx["pulses"] = pulses[:6]
        if kind == "beat" and song.grid[b] - song.grid[a] >= 2.5:
            fx["drift"] = drift
            drift = -drift
        out.append(fx)
    return out


def build(project: Project, sound: dict, shot_beats: int = 0, log=print) -> dict:
    """Rebuild the rough cut as a beat edit. shot_beats 0 follows the music
    (pacing from its energy and sections); 1, 2, 4 or 8 fixes every shot's
    length. The talking edit is kept in work/roughcut_talk.json."""
    if not sound.get("beats"):  # a song's beat grid, or modes.no_music_grid for a cut with no song
        raise ValueError("Pick a song first: the beat edit follows its beat.")
    fixed = shot_beats if shot_beats in SHOT_BEATS else 0
    media = project.read_json(project.media_index_path, []) or []
    mids = {m["id"]: m for m in media}
    hls = [h for h in clean_highlights(sound.get("highlights")) if h["media"] in mids]
    L = edit_length(project, sound, hls)
    from . import edit as ed, musicmap
    try:
        mm = musicmap.for_sound(project, sound)
    except Exception as e:  # noqa: BLE001 - pace evenly without a map
        log(f"music map failed: {e}")
        mm = None
    grid = timeline_grid(sound, L * 1.15)
    if len(grid) < 5:
        raise ValueError("The song is too short for a beat edit.")
    song = Song(grid, sound, mm)
    look = ed.resolve(sound, project.brief)
    style = look["style"]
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
    end_i = choose_end(song, L)
    LEAD = 0.12
    need = [h["e"] - h["s"] + LEAD + 0.25 for h in hls]
    # highlights start on downbeats, spread evenly through the edit
    slots = []  # (kind, highlight index or None, i0, i1) on the grid
    i = 0
    hl_beats = sum(max(1, math.ceil(d / song.period)) for d in need)
    free = max(0, end_i - hl_beats)
    for k, h in enumerate(hls):
        before = sum(max(1, math.ceil(d / song.period)) for d in need[:k])
        want = round(free * (k + 1) / (len(hls) + 1)) + before
        want = max(i, min(want, end_i - 1))
        s0 = want
        while s0 < end_i - 1 and not song.downbeat(s0):
            s0 += 1
        if s0 - i < 2 and i > 0:  # don't leave a sliver of b-roll
            s0 = i
        slots += [("beat", None, a, b) for a, b in fill(song, i, s0, fixed, style)]
        j = s0 + 1
        while j < len(grid) - 1 and grid[j] - grid[s0] < need[k]:
            j += 1
        slots.append(("highlight", k, s0, j))
        i = j
    if i < end_i:
        slots += [("beat", None, a, b) for a, b in fill(song, i, end_i, fixed, style)]
    fxs = beat_fx(song, slots, sound.get("transitions") or "auto", sound.get("beat_fx", True) is not False, style)
    pool = shot_pool(project, media, hls, log=log)
    try:
        from .shotlook import Looks
        looks = Looks(project, [m for m in media if m["id"] in {s["media"] for s in pool}], log=log)
    except Exception as e:  # noqa: BLE001
        log(f"shot looks failed: {e}")
        looks = None
    want = [{"len": grid[b] - grid[a], "energy": song.e(a, b) if mm else None}
            for kind, _, a, b in slots if kind == "beat"]
    shots = iter(pick_shots(pool, want, looks))
    clips = []
    for n, (kind, k, a, b) in enumerate(slots):
        L_s = round(grid[b] - grid[a], 3)
        fx = fxs[n]
        if kind == "highlight":
            h = hls[k]
            m = mids[h["media"]]
            s0 = max(0.0, h["s"] - LEAD)
            s1 = min(float(m.get("duration") or 1e9), s0 + L_s)
            ws = [dict(w) for w in words_of.get(h["media"], []) if w["s"] >= h["s"] - 0.05 and w["e"] <= h["e"] + 0.05]
            clips.append({"id": f"h{n:03d}", "media": h["media"], "kind": "highlight", "question_id": None,
                          "objectives": [], "enabled": True, "start": s0, "end": s1, "highlight": h["id"],
                          "text": h["text"] or " ".join(w["w"] for w in ws), "words": ws,
                          "pieces": [[round(s0, 3), round(s1, 3)]], "fx": fx})
        else:
            mid, s0, s1 = next(shots, (None, 0, 0))
            if not mid:
                continue
            clips.append({"id": f"b{n:03d}", "media": mid, "kind": "beat", "question_id": None, "objectives": [],
                          "enabled": True, "start": s0, "end": s1, "text": "", "words": [],
                          "pieces": [[s0, s1]], "fx": fx, "energy": round(song.e(a, b), 2)})
    rc = {"version": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "order": "beat", "beat_edit": True,
          "questions": [], "objectives": [], "settings": (rc_old or {}).get("settings") or project.brief.get("rough_cut") or {},
          "target_length_s": grid[end_i], "approved": False, "shot_beats": fixed, "clips": clips,
          "music_map": musicmap.describe(mm)}
    project.write_json(project.roughcut_path, rc)
    log(f"beat edit: {len(clips)} shots, {len(hls)} highlights, {grid[end_i]:.1f}s; {musicmap.describe(mm)}")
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
