"""The editor's judgement, shared by clip picking, rendering and the preview.

Clip picking and clean cuts (used by parse):
    mark_edit_words   false starts ("we went to the, we drove to the shop"),
                      lead-ins ("So, ...") and trailing tags ("..., so yeah")
    refine_pieces     no micro-pieces, no cuts that save almost nothing
    snap_to_quiet     move every cut point into the quietest moment nearby, so
                      no word loses its first or last sound
    dedupe_retakes    the same line said twice: keep the better take

Look of the cut (used by render and mirrored in roughcut.html editPlan):
    resolve           the editing style (calm / balanced / dynamic) from the
                      sound settings or, on auto, from the brief's direction
    plan              per piece: punch-in zoom on jump cuts, slow push-in,
                      and the transition into it at camera / section changes
"""
from __future__ import annotations

import difflib
import re
import wave
from pathlib import Path

import numpy as np

# --- words ---------------------------------------------------------------------

LEAD_INS = {"so", "and", "well", "yeah", "okay", "ok", "alright", "right", "um", "uh", "anyway"}
TAILS = {"yeah", "so", "um", "uh", "and", "but", "anyway", "right"}
TAIL_PHRASES = [("you", "know"), ("so", "yeah"), ("and", "yeah"), ("or", "whatever"), ("and", "stuff")]
DANGLING = {"and", "but", "because", "so", "or", "which", "that", "then"}


def _n(t: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", "", (t or "").lower()).strip()


def mark_edit_words(words: list[dict]) -> None:
    """Mark words an editor would lift out of a clip. Marks use the same
    `filler` field the player already shows (and lets you restore)."""
    live = [i for i, w in enumerate(words) if not w.get("filler")]
    n = [_n(w["w"]) for w in words]
    # false starts: a 2-4 word run repeated within a few words, e.g.
    # "we went to the - we went to the shop" or "it's a, it's a great tool"
    i = 0
    while i < len(live):
        done = False
        for k in (4, 3, 2):
            for gap in range(0, 4):
                a = live[i:i + k]
                b = live[i + k + gap:i + 2 * k + gap]
                if len(a) == k and len(b) == k and [n[x] for x in a] == [n[x] for x in b] and all(n[x] for x in a):
                    for x in live[i:i + k + gap]:
                        words[x]["filler"] = "restart"
                    i += k + gap
                    done = True
                    break
            if done:
                break
        if not done:
            i += 1
    # a sentence restarted mid-way: "the thing that, what we found was"
    # (only when Whisper marked the break with a dash)
    for x in live:
        if words[x]["w"].rstrip().endswith(("--", "—", "-")) and not words[x].get("filler"):
            j = x
            while j >= 0 and not words[j]["w"].rstrip().endswith((".", "?", "!", ",")) and x - j < 6:
                words[j]["filler"] = "restart"
                j -= 1
    live = [i for i, w in enumerate(words) if not w.get("filler")]
    # lead-ins: "So, ..." / "And ..." at the very start of a clip
    k = 0
    while k < min(2, len(live) - 4) and n[live[k]] in LEAD_INS:
        words[live[k]]["filler"] = "lead"
        k += 1
    # tails: "..., you know", "so yeah" after the last full sentence
    live = [i for i, w in enumerate(words) if not w.get("filler")]
    for _ in range(3):
        if len(live) < 6:
            break
        last2 = tuple(n[x] for x in live[-2:])
        if last2 in TAIL_PHRASES and _ends_clause(words[live[-3]]):
            for x in live[-2:]:
                words[x]["filler"] = "tail"
            live = live[:-2]
        elif n[live[-1]] in TAILS and _ends_clause(words[live[-2]]):
            words[live[-1]]["filler"] = "tail"
            live = live[:-1]
        else:
            break


def _ends_clause(w: dict) -> bool:
    t = (w.get("w") or "").rstrip()
    return bool(t) and t[-1] in ".,!?"


def completeness(words: list[dict]) -> float:
    """1.0 for a clip that starts cleanly and ends on a full stop."""
    live = [w for w in words if not w.get("filler")]
    if not live:
        return 0.0
    end = 1.0 if live[-1]["w"].rstrip().endswith((".", "!", "?")) else 0.4
    start = 0.5 if _n(live[0]["w"]) in DANGLING else 1.0
    return 0.65 * end + 0.35 * start


def pace(words: list[dict], dur: float) -> float:
    """Delivery: 2-3.8 words a second reads as confident; very slow drags."""
    n = sum(1 for w in words if not w.get("filler"))
    if dur <= 0 or not n:
        return 0.0
    wps = n / dur
    if 1.9 <= wps <= 3.9:
        return 1.0
    return max(0.3, 1 - min(abs(wps - 1.9), abs(wps - 3.9)) * 0.5)


def _text(c: dict) -> list[str]:
    return [_n(w["w"]) for w in c.get("words") or [] if not w.get("filler") and _n(w["w"])]


def dedupe_retakes(clips: list[dict], threshold: float = 0.62) -> None:
    """Mark the weaker of two near-identical takes with `retake_of`."""
    cand = [c for c in clips if c.get("kind") != "question" and len(_text(c)) >= 6]
    toks = {id(c): _text(c) for c in cand}
    for c in cand:
        c.pop("retake_of", None)
    for i, a in enumerate(cand):
        for b in cand[i + 1:]:
            ta, tb = toks[id(a)], toks[id(b)]
            sa, sb = set(ta), set(tb)
            if len(sa & sb) / max(1, min(len(sa), len(sb))) < 0.55:
                continue
            if difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio() < threshold:
                continue
            worse, better = (a, b) if a.get("score", 0) < b.get("score", 0) else (b, a)
            if not worse.get("retake_of"):
                worse["retake_of"] = better.get("id") or "?"


# --- clean cut points -------------------------------------------------------------

MIN_PIECE = 0.45   # shorter kept bits sound chopped: bridge them instead
MIN_GAIN = 0.12    # a cut must save at least this much time to be worth it


def refine_pieces(pieces: list[list[float]], words: list[dict] | None = None) -> list[list[float]]:
    """Join pieces split by a pause that saves almost no time, and bridge
    stubs too short to hear as speech. Gaps where a word was taken out
    (a filler, a stutter) are a deliberate edit and stay cut."""
    removed = [(w["s"] + w["e"]) / 2 for w in words or [] if w.get("filler")]

    def silent(a: float, b: float) -> bool:
        return not any(a <= m <= b for m in removed)
    out: list[list[float]] = []
    for a, b in pieces:
        if out and a - out[-1][1] < MIN_GAIN and silent(out[-1][1], a):
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    i = 0
    while i < len(out):
        a, b = out[i]
        if b - a < MIN_PIECE and len(out) > 1:
            gl = a - out[i - 1][1] if i > 0 and silent(out[i - 1][1], a) else 1e9
            gr = out[i + 1][0] - b if i + 1 < len(out) and silent(b, out[i + 1][0]) else 1e9
            if min(gl, gr) < 0.35:
                if gl <= gr:
                    out[i - 1][1] = b
                else:
                    out[i + 1][0] = a
                out.pop(i)
                continue
        i += 1
    return [[round(a, 3), round(b, 3)] for a, b in out]


class Energy:
    """10 ms loudness frames of a 16 kHz mono WAV (what ingest writes)."""
    HOP = 0.01

    def __init__(self, path: Path, offset: float = 0.0):
        self.offset = offset  # source time minus this file's time
        with wave.open(str(path), "rb") as f:
            sr, ch, sw = f.getframerate(), f.getnchannels(), f.getsampwidth()
            if sw != 2:
                raise ValueError("16-bit WAV expected")
            hop = max(1, int(sr * self.HOP)) * ch
            frames = []
            while True:
                raw = f.readframes(sr * 60)
                if not raw:
                    break
                x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                n = len(x) // hop * hop
                if n:
                    frames.append(np.sqrt(np.mean((x[:n].reshape(-1, hop) / 32768.0) ** 2, axis=1)))
        self.rms = np.concatenate(frames) if frames else np.zeros(1, np.float32)

    def quietest(self, lo: float, hi: float, near: float) -> float:
        """Source time of the quietest 10 ms in [lo, hi], gently preferring
        points close to `near`."""
        if hi - lo < self.HOP * 2:
            return near
        i0 = max(0, int((lo - self.offset) / self.HOP))
        i1 = min(len(self.rms), int((hi - self.offset) / self.HOP) + 1)
        if i1 - i0 < 2:
            return near
        seg = self.rms[i0:i1]
        t = self.offset + (np.arange(i0, i1) + 0.5) * self.HOP
        floor = float(np.percentile(self.rms, 10)) if len(self.rms) > 10 else 0.0
        cost = np.maximum(seg - floor, 0) + 0.004 * np.abs(t - near) / 0.1
        return float(t[int(np.argmin(cost))])


def snap_to_quiet(pieces: list[list[float]], words: list[dict], energy: Energy | None,
                  reach: float = 0.12) -> list[list[float]]:
    """Move each cut point into the quietest moment between the words around
    it, so consonants aren't clipped and breaths don't pop."""
    if not energy or not pieces:
        return pieces
    ws = sorted(words, key=lambda w: w["s"])
    out = []
    for i, (a, b) in enumerate(pieces):
        idx = [k for k, w in enumerate(ws) if w["s"] >= a - 0.05 and w["e"] <= b + 0.05 and not w.get("filler")]
        if not idx:
            out.append([a, b])
            continue
        first, last = ws[idx[0]]["s"], ws[idx[-1]]["e"]
        # never reach past the neighbouring words, kept or removed
        prev_end = ws[idx[0] - 1]["e"] if idx[0] > 0 else a - reach
        next_start = ws[idx[-1] + 1]["s"] if idx[-1] + 1 < len(ws) else b + reach
        lo_a = max(a - reach, prev_end, out[-1][1] if out else -1e9)
        na = energy.quietest(lo_a, min(first, a + 0.04), a)
        hi_b = min(b + reach, next_start, pieces[i + 1][0] if i + 1 < len(pieces) else 1e9)
        nb = energy.quietest(max(last, b - 0.04), hi_b, b)
        na, nb = max(0.0, min(na, first)), max(nb, last)
        if nb - na > 0.05:
            out.append([round(na, 3), round(nb, 3)])
    return out


def energy_for(project, media: dict, media_all: dict) -> Energy | None:
    """The loudness track the transcript was made from (synced audio if any)."""
    try:
        sync = media.get("synced_audio")
        if sync and sync.get("media") in media_all and media_all[sync["media"]].get("wav"):
            return Energy(project.root / media_all[sync["media"]]["wav"], offset=float(sync.get("offset") or 0))
        if media.get("wav"):
            return Energy(project.root / media["wav"])
    except Exception:  # noqa: BLE001 - cut points just stay where the words put them
        return None
    return None


# --- style, motion and transitions ------------------------------------------------

STYLES = {
    "calm": {"label": "Calm", "transition": "dissolve", "dur": 0.6, "punch": 1.08, "push": 0.035},
    "balanced": {"label": "Balanced", "transition": "dissolve", "dur": 0.4, "punch": 1.12, "push": 0.045},
    "dynamic": {"label": "Dynamic", "transition": "whip", "dur": 0.28, "punch": 1.18, "push": 0.06},
}
# name -> ffmpeg xfade transition
TRANSITIONS = {"cut": None, "dissolve": "fade", "dip": "fadeblack", "flash": "fadewhite",
               "whip": "smoothleft", "zoom": "zoomin", "blur": "hblur", "slide": "slideleft",
               "iris": "circleopen", "pixel": "pixelize", "wind": "hlwind", "squeeze": "squeezeh",
               "luma": "fadegrays", "push": "coverleft", "radial": "radial"}
TRANSITION_LABELS = {"auto": "Auto", "cut": "Hard cut", "dissolve": "Dissolve", "dip": "Dip to black",
                     "flash": "Flash", "whip": "Whip", "zoom": "Zoom", "blur": "Blur", "slide": "Slide",
                     "iris": "Iris", "pixel": "Pixelate", "wind": "Wind", "squeeze": "Squeeze",
                     "luma": "Mono fade", "push": "Push", "radial": "Clock wipe"}
MOTION_LABELS = {"auto": "Auto", "off": "Off", "subtle": "Subtle", "dynamic": "Dynamic"}
CALM_WORDS = ("calm", "documentary", "slow", "gentle", "warm", "reflective", "quiet", "soft", "intimate",
              "cinematic", "elegant", "minimal", "thoughtful", "relaxed", "peaceful")
DYNAMIC_WORDS = ("energetic", "energy", "fast", "punchy", "hype", "dynamic", "bold", "social", "tiktok",
                 "reel", "reels", "shorts", "upbeat", "exciting", "playful", "fun", "snappy", "quick")


def auto_style(brief: dict | None) -> str:
    t = " ".join(str((brief or {}).get(k) or "") for k in ("creative_direction", "feel", "title")).lower()
    d = sum(1 for w in DYNAMIC_WORDS if re.search(rf"\b{w}\b", t))
    c = sum(1 for w in CALM_WORDS if re.search(rf"\b{w}\b", t))
    return "dynamic" if d > c else "calm" if c > d else "balanced"


def resolve(sound: dict | None, brief: dict | None = None) -> dict:
    """Effective editing look: style, transition (ffmpeg name), duration,
    punch-in zoom and push-in amount."""
    sound = sound or {}
    style = sound.get("edit_style") if sound.get("edit_style") in STYLES else auto_style(brief)
    s = STYLES[style]
    tr = sound.get("transitions") or "auto"
    if tr not in TRANSITIONS:
        tr = s["transition"]
    motion = sound.get("motion") or "auto"
    if motion not in MOTION_LABELS:
        motion = "auto"
    if motion == "auto":
        motion = "dynamic" if style == "dynamic" else "subtle"
    punch, push = s["punch"], s["push"]
    if motion == "off":
        punch, push = 1.0, 0.0
    elif motion == "dynamic":
        punch, push = max(punch, 1.16), max(push, 0.06)
    dur = sound.get("transition_s")
    try:
        dur = float(dur) if dur not in (None, "") else s["dur"]
    except (TypeError, ValueError):
        dur = s["dur"]
    if tr == "dip" and sound.get("transition_s") in (None, ""):
        dur = 0.3
    return {"style": style, "transition": tr, "xfade": TRANSITIONS[tr], "dur": max(0.1, min(2.0, dur)),
            "motion": motion, "punch": punch, "push": push, "beat_fx": sound.get("beat_fx", True) is not False}


def plan(edl: list[dict], clips: dict, look: dict) -> list[dict]:
    """Per piece of the edit: {zoom, push, cx, cy, trans (xfade name or None),
    tdur, kind}. kind is how it joins the piece before it: start, jump (same
    shot, words removed), clip (same camera, another moment), camera, section."""
    out = []
    zoom = 1.0
    for i, p in enumerate(edl):
        c = clips.get(p["clip"]) or {}
        dur = p["out"] - p["in"]
        if i == 0:
            kind = "start"
        else:
            q = edl[i - 1]
            pc = clips.get(q["clip"]) or {}
            if (c.get("question_id") or None) != (pc.get("question_id") or None) and c.get("kind") == "answer":
                kind = "section"
            elif q["media"]["id"] != p["media"]["id"]:
                kind = "camera"
            elif q["clip"] == p["clip"]:
                kind = "jump"
            else:
                kind = "clip"
            if kind in ("jump", "clip") and abs(p["in"] - q["out"]) < 0.08:
                kind = "continuous"  # no visible cut: same frame continues
            elif kind == "clip" and not c.get("question_id") and abs(p["in"] - q["out"]) > 20:
                kind = "section"  # a big jump through the take: the story moves on
        fx = c.get("fx") or {}
        if c.get("kind") in ("beat", "highlight"):
            kind = "beat"  # beat edit: cuts on the music, every shot framed full
        trans, tdur = None, 0.0
        if kind == "beat" and fx.get("trans") in TRANSITIONS and TRANSITIONS[fx["trans"]] and look["xfade"] and i:
            prev_len = edl[i - 1]["out"] - edl[i - 1]["in"]
            tdur = round(min(look["dur"], dur * 0.45, max(0.1, prev_len * 0.6)), 3)
            trans = TRANSITIONS[fx["trans"]] if tdur >= 0.1 else None
            tdur = tdur if trans else 0.0
        if kind in ("section", "camera") and look["xfade"]:
            prev_len = edl[i - 1]["out"] - edl[i - 1]["in"]
            tdur = round(min(look["dur"], dur * 0.45, max(0.1, prev_len * 0.6)), 3)
            if tdur >= 0.1:
                trans = look["xfade"]
            else:
                tdur = 0.0
        if kind in ("start", "section", "camera", "beat"):
            zoom = 1.0
        elif kind in ("jump", "clip") and look["punch"] > 1.001:
            zoom = look["punch"] if zoom == 1.0 else 1.0  # punch in / back out on each jump cut
        push = look["push"] if dur >= 2.0 else 0.0
        item = {"zoom": round(zoom, 3), "push": push, "cx": 0.5, "cy": 0.42, "trans": trans,
                "tdur": tdur, "kind": kind}
        if kind == "beat" and look.get("beat_fx", True):
            # only the first piece of a clip gets the cut effect; pulses are clip-relative
            first = not i or edl[i - 1]["clip"] != p["clip"]
            if first and fx.get("cut") in CUT_FX and not trans:
                item["cut"] = fx["cut"]
            off = p["in"] - (c.get("start") or p["in"])
            item["pulses"] = [round(x - off, 3) for x in fx.get("pulses") or [] if 0.05 < x - off < dur - 0.05]
            item["drift"] = int(fx.get("drift") or 0)
            if look["push"] <= 0.001:
                item["drift"] = 0
            if item["drift"]:
                item["push"] = max(push, 0.05)
        out.append(item)
    return out


CUT_FX = {"flash": "Flash on the beat", "punch": "Punch-in", "dip": "Fade up from black"}
PULSE_AMP = 0.045   # zoom bump on a downbeat
PULSE_DECAY = 0.14  # seconds


def zoom_expr(push: float, dur: float, pulses=(), cut: str | None = None, drift: int = 1) -> str:
    """Zoom factor over time t (seconds into the piece): slow push in (or pull
    out when drift < 0), a decaying bump on each pulse, a punch on the cut."""
    terms = ["1"]
    if push > 0.001 and dur > 0.5:
        k = f"min(t/{dur:.3f},1)" if drift >= 0 else f"(1-min(t/{dur:.3f},1))"
        terms.append(f"{push:.4f}*{k}")
    for tb in list(pulses)[:6]:
        terms.append(f"{PULSE_AMP:.3f}*exp(-(t-{tb:.3f})/{PULSE_DECAY})*gte(t,{tb:.3f})")
    if cut == "punch":
        terms.append(f"0.16*exp(-t/0.11)")
    return "+".join(terms)


def zoom_filters(z: float, push: float, dur: float, W: int, H: int, pulses=(), cut: str | None = None,
                 drift: int = 1) -> tuple[list[str], list[str]]:
    """(filters before scaling to W x H, filters after) for a static punch-in
    of `z`, a slow push of `push` over `dur` seconds, beat pulses and a cut effect."""
    pre, post = [], []
    if z > 1.001:
        pre.append(f"crop=w='2*trunc(iw/{z:.4f}/2)':h='2*trunc(ih/{z:.4f}/2)':x='(iw-ow)/2':y='(ih-oh)*0.42'")
    moving = (push > 0.001 and dur > 0.5) or pulses or cut == "punch"
    if moving:
        e = zoom_expr(push, dur, pulses, cut, drift)
        post.append(f"scale=w='2*trunc({W}*({e})/2)':h=-2:eval=frame:flags=bicubic")
        if cut == "punch":  # a short shake that settles with the punch
            post.append(f"crop={W}:{H}:x='(iw-ow)/2+iw*0.010*sin(t*55)*exp(-t/0.1)':"
                        f"y='(ih-oh)*0.42+ih*0.008*cos(t*47)*exp(-t/0.1)'")
        else:
            post.append(f"crop={W}:{H}:x='(iw-ow)/2':y='(ih-oh)*0.42'")
    if cut == "flash":
        post.append("fade=t=in:st=0:d=0.24:color=white")
    elif cut == "dip":
        post.append("fade=t=in:st=0:d=0.4:color=black")
    return pre, post


# --- added in the merged pass: sentence retakes, trailing fragments, hooks -------

ENDS = (".", "!", "?")
HOOKS = {"you", "your", "never", "always", "secret", "mistake", "mistakes", "best", "worst", "why",
         "how", "most", "first", "biggest", "actually", "truth", "problem", "favourite", "favorite"}


def sentences(words: list[dict], pause_s: float = 0.7) -> list[tuple[int, int]]:
    """[i0, i1) word ranges of sentences: punctuation or a long pause ends one."""
    out, a = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or words[i - 1]["w"].rstrip().endswith(ENDS) or words[i]["s"] - words[i - 1]["e"] >= pause_s:
            out.append((a, i))
            a = i
    return [x for x in out if x[1] > x[0]]


def mark_retakes(words: list[dict]) -> int:
    """A whole line said again: "We started in. We started in 2019 with two
    people." When a sentence's opening is repeated by one of the next two
    sentences, drop the earlier take (marked 'restart') and keep the later."""
    sents = sentences(words)
    toks = [[_n(w["w"]) for w in words[a:b] if _n(w["w"])] for a, b in sents]
    n = 0
    for k, (a, b) in enumerate(sents):
        t = toks[k]
        if len(t) < 2 or all(w.get("filler") for w in words[a:b]):
            continue
        for j in (k + 1, k + 2):
            if j >= len(sents) or len(toks[j]) < 2:
                continue
            head = t[:8]
            other = toks[j][:len(head)]
            if (len(head) >= 3 or len(toks[j]) > len(t)) and len(toks[j]) >= len(t) * 0.6 \
                    and difflib.SequenceMatcher(None, head, other).ratio() >= 0.75:
                for w in words[a:b]:
                    w.setdefault("filler", "restart")
                n += 1
                break
    return n


def trim_fragment(words: list[dict]) -> None:
    """End on a finished sentence when the clip trails off mid-thought
    ("... people loved it. And then we kind of")."""
    live = [w for w in words if not w.get("filler")]
    if len(live) < 10 or live[-1]["w"].rstrip().endswith(ENDS):
        return
    ends = [i for i, w in enumerate(live) if w["w"].rstrip().endswith(ENDS)]
    if ends and ends[-1] >= len(live) * 0.5 and len(live) - 1 - ends[-1] <= 12:
        for w in live[ends[-1] + 1:]:
            w["filler"] = "tail"


def hook(words: list[dict]) -> float:
    """1.0 when the opening line grabs: a number, 'you', stakes or contrast."""
    head = [_n(w["w"]) for w in words if not w.get("filler")][:14]
    return 1.0 if any(t.isdigit() or t in HOOKS for t in head) else 0.0


# --- J and L cuts in the dialogue ---------------------------------------------------

J_LEAD = 0.08   # the next line's sound starts this early at a clip change
L_TAIL = 0.25   # the outgoing room sound runs on this long under the next shot


def word_room(words: list[dict], t_in: float, t_out: float) -> tuple[float, float]:
    """Free source time before t_in and after t_out that holds no word, so an
    audio handle can't pull a removed 'um' or the next sentence back in."""
    before = after = 10.0
    for w in words:
        if w["e"] <= t_in + 0.01:
            before = min(before, t_in - w["e"])
        if w["s"] >= t_out - 0.01:
            after = min(after, w["s"] - t_out)
    return max(0.0, before - 0.02), max(0.0, after - 0.02)


# --- finishing looks ------------------------------------------------------------------

FINISHES = {  # key: (label, ffmpeg chain on the joined picture)
    "clean": ("Clean", ""),
    "film": ("Film", "noise=c0s=7:c0f=t+u,vignette=angle=PI/5"),
    "vignette": ("Vignette", "vignette=angle=PI/4.5"),
    "glow": ("Soft glow", "split[g0][g1];[g1]gblur=sigma=14[g2];[g0][g2]blend=all_mode=screen:all_opacity=0.22"),
    "halation": ("Halation", "split[h0][h1];[h1]curves=all='0/0 0.72/0 1/1',gblur=sigma=16,"
                             "colorchannelmixer=rr=1:gg=0.38:bb=0.22[h2];[h0][h2]blend=all_mode=screen:all_opacity=0.55"),
    "cinema": ("Cinema 2.39", "noise=c0s=6:c0f=t+u,vignette=angle=PI/5,"
                              "drawbox=x=0:y=0:w=iw:h='if(gt(iw,ih),ih*0.128,0)':color=black:t=fill,"
                              "drawbox=x=0:y='ih-if(gt(iw,ih),ih*0.128,0)':w=iw:h='if(gt(iw,ih),ih*0.128,0)':color=black:t=fill"),
    "lens": ("Lens", "rgbashift=rh=-2:bh=2,vignette=angle=PI/4.2"),
}
