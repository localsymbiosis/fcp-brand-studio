"""Titles and text on the edit's timeline, with motion-graphics presets.

Each title sits at a time on the edited timeline (not on a clip), so it stays
put when you trim. The export draws them with libass (ASS subtitles) — the
same engine that already burns captions — so no extra software is needed.
The browser preview in roughcut.html mirrors these presets in CSS.
"""
from __future__ import annotations

import random
import uuid

from .project import Project

PRESETS = {
    "fade": "Clean fade",
    "typewriter": "Typewriter",
    "decode": "Decode",
    "slide": "Lower third",
    "glitch": "Glitch",
    "pop": "Word pop",
    "tracking": "Cinematic tracking",
    "hud": "HUD frame",
    "wipe": "Wipe reveal",
    "rise": "Word rise",
    "focus": "Focus pull",
    "underline": "Underline",
    "kinetic": "Kinetic slam",
    "highlight": "Marker highlight",
    "beat": "On the beat",
}
POSITIONS = ["upper-left", "upper-right", "center", "lower-left", "lower-center", "lower-right"]
SIZES = {"s": 3.4, "m": 4.8, "l": 6.8, "xl": 9.5}  # % of the frame's short side
FONTS = ("heading", "body", "mono")
MONO = "Menlo"
GLYPHS = "01#%&@$<>/=+*ABCDEFGHKXZ"
IN_S, OUT_S = 0.7, 0.35

DEFAULT_TEXT = {"text": "Title", "sub": "", "at": 0.0, "dur": 4.0, "preset": "slide", "pos": "lower-left",
                "size": "m", "font": "heading", "color": "text", "upper": True, "backdrop": False,
                "beats": []}


def texts_path(project: Project):
    return project.work / "texts.json"


def clean(item: dict) -> dict:
    t = {**DEFAULT_TEXT, **{k: v for k, v in (item or {}).items() if k in DEFAULT_TEXT or k == "id"}}
    t["id"] = str(t.get("id") or uuid.uuid4().hex[:8])
    t["text"] = str(t["text"])[:200]
    t["sub"] = str(t["sub"] or "")[:200]
    t["at"] = round(max(0.0, float(t["at"])), 3)
    t["dur"] = round(min(600.0, max(0.5, float(t["dur"]))), 3)
    if t["preset"] not in PRESETS:
        t["preset"] = "fade"
    if t["pos"] not in POSITIONS:
        t["pos"] = "lower-left"
    if t["size"] not in SIZES:
        t["size"] = "m"
    if t["font"] not in FONTS:
        t["font"] = "heading"
    t["color"] = "accent" if t["color"] == "accent" else "text"
    t["upper"], t["backdrop"] = bool(t["upper"]), bool(t["backdrop"])
    try:
        t["beats"] = [round(float(x), 3) for x in t.get("beats") or [] if 0 <= float(x) < t["dur"]][:40]
    except (TypeError, ValueError):
        t["beats"] = []
    return t


def word_times(t: dict) -> list[float]:
    """When each word of an "On the beat" title lands, in seconds from its start."""
    n = len(t["text"].split())
    bt = list(t.get("beats") or [])
    while len(bt) < n:
        bt.append((bt[-1] if bt else -0.25) + 0.25)
    return bt[:n]


def fit_to_beats(t: dict, grid: list[float]) -> dict:
    """Start an "On the beat" title on the nearest beat and land a word on each beat after."""
    if t.get("preset") != "beat" or len(grid) < 2:
        return t
    at = min(grid, key=lambda g: abs(g - t["at"]))
    n = len(t["text"].split())
    period = (grid[-1] - grid[0]) / max(1, len(grid) - 1)
    step = 2 if period < 0.36 else 1  # fast songs: a word every other beat
    later = [g for g in grid if g >= at - 1e-3][: n * step: step]
    t = dict(t, at=round(at, 3), beats=[round(g - at, 3) for g in later])
    t["dur"] = round(max(t["dur"], (t["beats"][-1] if t["beats"] else 0) + 1.2), 3)
    return clean(t)


def load_texts(project: Project) -> list[dict]:
    return [clean(x) for x in project.read_json(texts_path(project), []) or []]


def save_texts(project: Project, items: list[dict], grid: list[float] | None = None) -> list[dict]:
    out = sorted((fit_to_beats(clean(x), grid or []) for x in items or []), key=lambda x: x["at"])
    project.write_json(texts_path(project), out)
    return out


# --- layout (mirrored in roughcut.html motionLayout) -------------------------------

def layout(t: dict, W: int, H: int) -> dict:
    tall = H > W * 1.2
    unit = min(W, H)
    size = unit * SIZES[t["size"]] / 100 * (1.1 if tall else 1)
    sub = max(unit * 0.024, size * 0.42) if t.get("sub") else 0
    bh = size * 1.2 + (sub * 1.6 if sub else 0)
    side, top = t["pos"].split("-")[-1], t["pos"].split("-")[0]
    ax = {"left": 0.0, "right": 1.0}.get(side, 0.5)
    x = {"left": W * 0.06, "right": W * 0.94}.get(side, W / 2)
    if top == "upper":
        y = H * (0.16 if tall else 0.1)
    elif top == "lower":
        y = H * (0.66 if tall else 0.84) - bh
    else:
        y = H / 2 - bh / 2
    return {"x": x, "y": y, "ax": ax, "an": {0.0: 7, 0.5: 8, 1.0: 9}[ax], "size": size, "sub": sub, "bh": bh,
            "tall": tall}


def est_width(text: str, size: float, mono: bool) -> float:
    return len(text) * size * (0.62 if mono else 0.58)


# --- ASS --------------------------------------------------------------------------

def _c(hex_color: str, alpha: int = 0) -> str:
    h = (hex_color or "#FFFFFF").lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return f"&H{alpha:02X}{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def _t(s: float) -> str:
    s = max(0.0, s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{sec:05.2f}"


def _e(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def _rect(w: float, h: float) -> str:
    return f"m 0 0 l {w:.0f} 0 {w:.0f} {h:.0f} 0 {h:.0f}"


def ass_events(texts: list[dict], kit: dict, W: int, H: int) -> list[str]:
    """Dialogue lines (layers 2-6) for every title, in the edit's timeline."""
    col = kit["colors"]
    fonts = {"heading": (kit["fonts"].get("heading") or {}).get("family") or "Helvetica Neue",
             "body": (kit["fonts"].get("body") or {}).get("family") or "Helvetica Neue", "mono": MONO}
    ev = []

    def add(layer, a, b, txt):
        if b > a + 0.005:
            ev.append(f"Dialogue: {layer},{_t(a)},{_t(b)},Motion,,0,0,0,,{txt}")

    for t in texts:
        L = layout(t, W, H)
        a, b = t["at"], t["at"] + t["dur"]
        text = t["text"].upper() if t["upper"] else t["text"]
        mono = t["font"] == "mono" or t["preset"] in ("typewriter", "decode")
        font = MONO if mono else fonts[t["font"]]
        fg = _c(col["accent"] if t["color"] == "accent" else col["text"])
        acc = _c(col["accent"])
        x, y, an, size = L["x"], L["y"], L["an"], L["size"]
        base = f"\\an{an}\\fn{font}\\fs{size:.0f}\\1c{fg}\\b1\\bord0\\shad{max(1, size / 22):.1f}\\4c&H000000&\\4a&H80&"
        pos = f"\\pos({x:.0f},{y:.0f})"
        out = int(OUT_S * 1000)
        p = t["preset"]
        rng = random.Random(t["id"])
        w = est_width(text, size, mono)
        left = x - w * L["ax"]
        if t["backdrop"]:
            add(2, a, b, f"{{\\an7\\pos(0,0)\\1c&H000000&\\1a&H70&\\bord0\\shad0\\fad(300,{out})\\p1}}{_rect(W, H)}")
        if p == "typewriter":
            step = min(0.06, 1.2 / max(1, len(text)))
            for k in range(len(text)):
                add(4, a + k * step, a + (k + 1) * step, f"{{{base}{pos}}}{_e(text[:k + 1])}{{\\1c{acc}}}▌")
            add(4, a + len(text) * step, b, f"{{{base}{pos}\\fad(0,{out})}}{_e(text)}")
        elif p == "decode":
            settle = 0.8
            k, dt = 0, 0.05
            while k * dt < settle:
                s = k * dt
                chars = [ch if (ch == " " or s >= 0.15 + 0.6 * i / max(1, len(text))) else rng.choice(GLYPHS)
                         for i, ch in enumerate(text)]
                add(4, a + s, a + s + dt, f"{{{base}{pos}}}{_e(''.join(chars))}")
                k += 1
            add(4, a + settle, b, f"{{{base}{pos}\\fad(0,{out})}}{_e(text)}")
        elif p == "slide":
            pad = size * 0.45
            pw, ph = w + pad * 2, L["bh"] + pad
            px, py = left - pad, y - pad / 2
            add(3, a, b, f"{{\\an7\\pos({px:.0f},{py:.0f})\\1c{_c(col['secondary'])}\\1a&H40&\\bord0\\shad0"
                         f"\\clip({px:.0f},0,{px:.0f},{H})\\t(0,420,\\clip({px:.0f},0,{px + pw:.0f},{H}))"
                         f"\\fad(0,{out})\\p1}}{_rect(pw, ph)}")
            bw = max(3, size * 0.12)
            add(4, a, b, f"{{\\an7\\pos({px - bw:.0f},{py:.0f})\\1c{acc}\\bord0\\shad0\\fscy0\\t(0,260,\\fscy100)"
                         f"\\fad(0,{out})\\p1}}{_rect(bw, ph)}")
            add(5, a, b, f"{{{base}\\move({x - size * 1.2:.0f},{y:.0f},{x:.0f},{y:.0f},120,560)\\fad(300,{out})}}{_e(text)}")
        elif p == "glitch":
            dt = 0.05
            for k in range(9):
                s = k * dt
                dx, dy = rng.uniform(-1, 1) * size * 0.18, rng.uniform(-1, 1) * size * 0.06
                al = rng.choice(["00", "30", "90"])
                add(3, a + s, a + s + dt, f"{{{base}\\pos({x + dx:.0f},{y + dy:.0f})\\1c&H0000FF&\\1a&H50&}}{_e(text)}")
                add(4, a + s, a + s + dt, f"{{{base}\\pos({x - dx:.0f},{y - dy:.0f})\\1c&HFFFF00&\\1a&H50&}}{_e(text)}")
                add(5, a + s, a + s + dt, f"{{{base}\\pos({x + dx * 0.3:.0f},{y:.0f})\\1a&H{al}&}}{_e(text)}")
            add(5, a + 0.45, b, f"{{{base}{pos}\\fad(0,{out})}}{_e(text)}")
        elif p == "pop":
            parts = []
            for i, word in enumerate(text.split()):
                t0 = i * 110
                parts.append(f"{{\\alpha&HFF&\\fscx145\\fscy145\\t({t0},{t0 + 1},\\alpha&H00&)"
                             f"\\t({t0},{t0 + 220},\\fscx100\\fscy100)}}{_e(word)} ")
            add(4, a, b, f"{{{base}{pos}\\fad(0,{out})}}{''.join(parts).rstrip()}")
        elif p == "tracking":
            add(4, a, b, f"{{{base}{pos}\\fsp{size * 0.5:.0f}\\blur8\\alpha&HFF&\\t(0,500,\\alpha&H00&)"
                         f"\\t(0,1100,0.5,\\fsp{size * 0.08:.0f}\\blur0)\\fad(0,{out})}}{_e(text)}")
        elif p == "hud":
            g = size * 0.35
            x0, y0, x1, y1 = left - g, y - g * 0.6, left + w + g, y + L["bh"] + g * 0.4
            arm, th = size * 0.55, max(2, size * 0.07)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            def bar(px, py, bw, bh_):
                return f"m {px:.0f} {py:.0f} l {px + bw:.0f} {py:.0f} {px + bw:.0f} {py + bh_:.0f} {px:.0f} {py + bh_:.0f} "
            shapes = {}  # an7 drawings: an L at each corner (two bars)
            for sx, sy, right, bottom in ((x0, y0, 0, 0), (x1 - arm, y0, 1, 0), (x0, y1 - arm, 0, 1),
                                          (x1 - arm, y1 - arm, 1, 1)):
                shapes[(sx, sy)] = (bar(0, (arm - th) * bottom, arm, th) + bar((arm - th) * right, 0, th, arm)).strip()
            for (sx, sy), d in shapes.items():
                fx, fy = cx + (sx - cx) * 0.4, cy + (sy - cy) * 0.4
                add(3, a, b, f"{{\\an7\\move({fx:.0f},{fy:.0f},{sx:.0f},{sy:.0f},0,380)\\1c{acc}\\bord0\\shad0"
                             f"\\fad(150,{out})\\p1}}{d}")
            add(4, a, b, f"{{{base}{pos}\\blur4\\alpha&HFF&\\t(200,560,\\alpha&H00&\\blur0)\\fad(0,{out})}}{_e(text)}")
        elif p == "wipe":
            r = left + w + size
            add(4, a, b, f"{{{base}{pos}\\clip({left - size:.0f},0,{left - size:.0f},{H})"
                         f"\\t(0,650,0.6,\\clip({left - size:.0f},0,{r:.0f},{H}))\\fad(0,{out})}}{_e(text)}")
            add(5, a, a + 0.65, f"{{\\an7\\move({left - size:.0f},{y:.0f},{r:.0f},{y:.0f})\\1c{acc}\\bord0\\shad0"
                                f"\\p1}}{_rect(max(2, size * 0.08), size * 1.2)}")
        elif p == "kinetic":
            # words slam in one after another with an overshoot; the last word in the accent colour
            parts, words = [], text.split()
            for i, word in enumerate(words):
                t0 = i * 140
                colr = f"\\1c{acc}" if i == len(words) - 1 and len(words) > 1 else ""
                parts.append(f"{{\\alpha&HFF&\\fscx40\\fscy40{colr}\\t({t0},{t0 + 1},\\alpha&H00&)"
                             f"\\t({t0},{t0 + 150},\\fscx118\\fscy118)\\t({t0 + 150},{t0 + 260},\\fscx100\\fscy100)}}"
                             f"{_e(word)} ")
            add(4, a, b, f"{{{base}{pos}\\fad(0,{out})}}{''.join(parts).rstrip()}")
        elif p == "beat":
            # a word lands on each beat: it slams in, in the accent colour, then settles
            parts, words = [], text.split()
            wt = word_times(t)
            for i, word in enumerate(words):
                t0 = int(wt[i] * 1000)
                t1 = int(wt[i + 1] * 1000) if i + 1 < len(words) else t0 + 400
                parts.append(f"{{\\alpha&HFF&\\fscx150\\fscy150\\1c{acc}\\t({t0},{t0 + 1},\\alpha&H00&)"
                             f"\\t({t0},{t0 + 140},\\fscx100\\fscy100)\\t({t1},{t1 + 120},\\1c{fg})}}{_e(word)} ")
            add(4, a, b, f"{{{base}{pos}\\fad(0,{out})}}{''.join(parts).rstrip()}")
        elif p == "highlight":
            # a marker stroke sweeps across behind the lower half of the words
            pad = size * 0.25
            hx, hy, hw, hh = left - pad, y + size * 0.55, w + pad * 2, size * 0.6
            add(3, a, b, f"{{\\an7\\pos({hx:.0f},{hy:.0f})\\1c{acc}\\1a&H30&\\bord0\\shad0"
                         f"\\clip({hx:.0f},0,{hx:.0f},{H})\\t(150,650,0.7,\\clip({hx:.0f},0,{hx + hw:.0f},{H}))"
                         f"\\fad(0,{out})\\p1}}{_rect(hw, hh)}")
            add(4, a, b, f"{{{base}{pos}\\fad(250,{out})}}{_e(text)}")
        elif p == "rise":  # the line drifts up into place while its words fade in one by one
            parts = []
            for i, word in enumerate(text.split()):
                t0 = i * 80
                parts.append(f"{{\\alpha&HFF&\\t({t0},{t0 + 260},\\alpha&H00&)}}{_e(word)} ")
            add(4, a, b, f"{{{base}\\move({x:.0f},{y + size * 0.55:.0f},{x:.0f},{y:.0f},0,520)\\fad(0,{out})}}"
                         f"{''.join(parts).rstrip()}")
        elif p == "focus":  # a rack focus: soft and slightly large, settling sharp
            add(4, a, b, f"{{{base}{pos}\\blur12\\fscx108\\fscy108\\alpha&HFF&"
                         f"\\t(0,650,0.5,\\blur0\\fscx100\\fscy100\\alpha&H00&)\\fad(0,{out})}}{_e(text)}")
        elif p == "underline":  # text fades up, an accent rule draws itself underneath
            th = max(3, size * 0.09)
            add(4, a, b, f"{{{base}{pos}\\fad(300,{out})}}{_e(text)}")
            add(5, a, b, f"{{\\an7\\pos({left:.0f},{y + size * 1.18:.0f})\\1c{acc}\\bord0\\shad0\\fscx0"
                         f"\\t(120,620,0.5,\\fscx100)\\fad(0,{out})\\p1}}{_rect(w, th)}")
        else:  # fade
            add(4, a, b, f"{{{base}{pos}\\fad(300,{out})}}{_e(text)}")
        if t["sub"]:
            sub = t["sub"].upper() if t["upper"] else t["sub"]
            sc = acc if t["color"] == "text" else _c(col["text"])
            sy = y + size * 1.25
            parts = []
            for i, ch in enumerate(sub):
                t0 = 350 + i * min(35, int(900 / max(1, len(sub))))
                parts.append(f"{{\\alpha&HFF&\\t({t0},{t0 + 1},\\alpha&H00&)}}{_e(ch)}")
            add(6, a, b, f"{{\\an{an}\\pos({x:.0f},{sy:.0f})\\fn{MONO}\\fs{L['sub']:.0f}\\1c{sc}\\b0\\bord0"
                         f"\\shad1\\4c&H000000&\\4a&H80&\\fsp{L['sub'] * 0.12:.1f}\\fad(0,{out})}}{''.join(parts)}")
    return ev


ASS_STYLE = ("Style: Motion,Helvetica Neue,48,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,"
             "1,0,0,7,0,0,0,1")
