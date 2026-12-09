"""Editor's polish: how the cut joins up.

An expert editor hides the seams. This module plans, for every piece of the
edit, the camera move and the transition into it, and smooths the dialogue:

* Jump cuts inside one shot alternate between a wide and a punched-in framing,
  so a removed "um" reads as a deliberate camera change, not a glitch.
* Long holds get a slow push-in, so a talking head never feels static.
* Where the story moves on (a new question, a new file, a big jump in time) the
  cut can carry a transition: dissolve, dip, flash, whip, zoom or blur. The
  transition is centred on the cut and uses handles from the source, so the
  edit's length (and captions, titles, music) stay exactly in sync.
* Dialogue joins with short equal-power crossfades, and at clip changes the
  outgoing room sound runs on a moment under the next picture (an L-cut)
  while the incoming sound leads in slightly (a J-cut). Handles never reach
  into a word the edit removed.

Settings live in sound.json next to the music (keys in DEFAULTS).
"""
from __future__ import annotations

import math

TRANSITIONS = {  # key: (label, ffmpeg xfade name)
    "cut": ("Hard cut", None),
    "smart": ("Smart", "fade"),
    "dissolve": ("Dissolve", "fade"),
    "dip": ("Dip to black", "fadeblack"),
    "flash": ("Flash", "fadewhite"),
    "whip": ("Whip pan", "smoothleft"),
    "zoom": ("Zoom through", "zoomin"),
    "blur": ("Blur", "hblur"),
}
FINISHES = {  # key: (label, ffmpeg -vf chain applied to the joined picture)
    "clean": ("Clean", ""),
    "film": ("Film", "noise=c0s=7:c0f=t+u,vignette=angle=PI/5"),
    "vignette": ("Vignette", "vignette=angle=PI/4.5"),
    "glow": ("Soft glow", "split[g0][g1];[g1]gblur=sigma=14[g2];[g0][g2]blend=all_mode=screen:all_opacity=0.22"),
}
DEFAULTS = {
    "transition_style": "smart",
    "transition_s": 0.4,
    "smooth_jumps": True,   # alternate punch-in on jump cuts
    "push_in": True,        # slow push on long holds
    "smooth_audio": True,   # crossfades, J and L cuts
    "finish": "clean",
}
PUNCH = 1.1        # punched-in framing for alternate jump cuts
PUSH_MAX = 0.045   # most a slow push adds over one piece
PUSH_MIN_S = 3.5   # pieces at least this long get a push
JUMP_GAP = 0.08    # source skips smaller than this play as one continuous take
SMART_GAP = 20.0   # with no questions, a jump this far through the source is a new beat
Y_BIAS = 0.38      # zooms keep heads in frame: anchor a little above centre


def settings(sound: dict | None) -> dict:
    sound = sound or {}
    s = {k: v if sound.get(k) is None else sound[k] for k, v in DEFAULTS.items()}
    if sound.get("transition_style") is None and sound.get("transitions") == "dip":
        s["transition_style"] = "dip"  # the older two-way setting
    if s["transition_style"] not in TRANSITIONS:
        s["transition_style"] = DEFAULTS["transition_style"]
    s["transitions"] = s["transition_style"]
    if s["finish"] not in FINISHES:
        s["finish"] = "clean"
    try:
        s["transition_s"] = max(0.15, min(1.5, float(s["transition_s"])))
    except (TypeError, ValueError):
        s["transition_s"] = DEFAULTS["transition_s"]
    return s


def _question(clips: dict, cid: str):
    c = clips.get(cid) or {}
    return c.get("question_id") or c.get("question")


def plan(edl: list[dict], rc: dict, sound: dict | None) -> list[dict]:
    """Per piece: zoom at its start and end, whether it is a jump cut, and the
    transition (xfade name, seconds) into it. Same maths as roughcut.html."""
    s = settings(sound)
    clips = {c["id"]: c for c in rc.get("clips", [])}
    has_q = bool(rc.get("questions"))
    style = s["transitions"]
    out, level = [], 0
    for i, p in enumerate(edl):
        dur = p["out"] - p["in"]
        trans, jump = None, False
        if i:
            q = edl[i - 1]
            same_media = q["media"]["id"] == p["media"]["id"]
            new_clip = q["clip"] != p["clip"]
            src_gap = p["in"] - q["out"]
            if style != "cut" and new_clip:
                if style == "smart":
                    beat = (_question(clips, p["clip"]) != _question(clips, q["clip"])) if has_q else (
                        same_media and abs(src_gap) > SMART_GAP)
                    if beat:
                        trans = "fade"
                else:
                    trans = TRANSITIONS[style][1]
            if trans:
                d = min(s["transition_s"], 0.45 * dur, 0.45 * (q["out"] - q["in"]))
                trans = (trans, round(d, 3)) if d >= 0.12 else None
            if not trans and same_media and (src_gap > JUMP_GAP or src_gap < -0.01):
                jump = True
        if trans or i == 0 or (not jump and edl[i - 1]["media"]["id"] != p["media"]["id"]):
            level = 0
        elif jump and s["smooth_jumps"]:
            level = 1 - level
        z0 = PUNCH if level else 1.0
        z1 = z0
        if s["push_in"] and dur >= PUSH_MIN_S:
            z1 = z0 + min(PUSH_MAX, 0.008 * dur)
        out.append({"zoom": (round(z0, 4), round(z1, 4)), "jump": jump, "trans": trans})
    return out


def handles(pl: list[dict], i: int) -> tuple[float, float]:
    """Seconds of extra source picture needed before/after piece i so
    transitions overlap around the cut without changing the edit's length."""
    hin = pl[i]["trans"][1] / 2 if pl[i]["trans"] else 0.0
    hout = pl[i + 1]["trans"][1] / 2 if i + 1 < len(pl) and pl[i + 1]["trans"] else 0.0
    return hin, hout


def zoom_filter(z0: float, z1: float, W: int, H: int, fps: int, frames: int) -> list[str]:
    """ffmpeg filters for a static punch-in or a slow push, on a W×H frame."""
    if z0 <= 1.0001 and z1 <= 1.0001:
        return []
    if abs(z1 - z0) < 1e-4:
        sw, sh = int(round(W * z0 / 2) * 2), int(round(H * z0 / 2) * 2)
        return [f"scale={sw}:{sh}:flags=bicubic", f"crop={W}:{H}:(iw-ow)/2:(ih-oh)*{Y_BIAS}"]
    # supersample 2x so the move glides instead of stepping a pixel at a time
    n = max(1, frames - 1)
    z = f"{z0:.5f}+{z1 - z0:.5f}*min(1,on/{n})"
    return [f"scale={W * 2}:{H * 2}:flags=bicubic",
            f"zoompan=z='{z}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)*{Y_BIAS}':d=1:s={W}x{H}:fps={fps}"]


# --- dialogue ---------------------------------------------------------------

J_LEAD = 0.08     # incoming sound starts this early at a clip change
L_TAIL = 0.25     # outgoing room sound carries on this long under the next shot
JUMP_X = 0.035    # half a crossfade inside one take
EDGE = 0.012      # minimum fade at a hard edge, removes clicks


def word_room(words: list[dict], t_in: float, t_out: float) -> tuple[float, float]:
    """Free source time before t_in and after t_out that holds no word (so an
    audio handle can't pull a removed 'um' or the next sentence back in)."""
    before = after = 10.0
    for w in words:
        if w["e"] <= t_in + 0.01:
            before = min(before, t_in - w["e"])
        if w["s"] >= t_out - 0.01:
            after = min(after, w["s"] - t_out)
    return max(0.0, before - 0.02), max(0.0, after - 0.02)


def audio_handles(edl: list[dict], i: int, smooth: bool, room: tuple[float, float],
                  src_bounds: tuple[float, float]) -> tuple[float, float]:
    if not smooth:
        return 0.0, 0.0
    p = edl[i]
    new_in = i == 0 or edl[i - 1]["clip"] != p["clip"]
    new_out = i == len(edl) - 1 or edl[i + 1]["clip"] != p["clip"]
    hin = (J_LEAD if new_in else JUMP_X) if i else 0.0
    hout = (L_TAIL if new_out else JUMP_X) if i < len(edl) - 1 else 0.0
    hin = min(hin, room[0], max(0.0, p["in"] - src_bounds[0]))
    hout = min(hout, room[1], max(0.0, src_bounds[1] - p["out"]))
    return round(hin, 4), round(hout, 4)


def _ramp(n: int):
    import numpy as np
    x = (np.arange(n, dtype=np.float32) + 0.5) / max(1, n)
    return np.sin(x * (math.pi / 2)).astype(np.float32)  # equal-power


def shape(buf, sr: int, hin: float, hout: float):
    """Fade a piece's audio (with handles) so neighbours crossfade at equal
    power: ramps mostly sit in the handles, a little inside the piece."""
    n = len(buf)
    a = min(n // 2, int(round((hin + min(max(hin, EDGE), 0.04)) * sr)))
    b = min(n // 2, int(round((hout + min(max(hout, EDGE), 0.04)) * sr)))
    if a > 0:
        buf[:a] *= _ramp(a)[:, None]
    if b > 0:
        buf[n - b:] *= _ramp(b)[::-1, None]
    return buf


def read_wav(path):
    import wave
    import numpy as np
    with wave.open(str(path), "rb") as w:
        ch, sw = w.getnchannels(), w.getsampwidth()
        data = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError("expected 16-bit audio")
    x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch)
    if ch == 1:
        x = np.repeat(x, 2, axis=1)
    return x[:, :2].copy()


def write_wav(path, buf, sr: int) -> None:
    import wave
    import numpy as np
    pcm = (np.clip(buf, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
