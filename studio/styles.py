"""Brand kits and how they're applied to an edit.

A brand kit lives in <library>/.brand-kits/<id>/kit.json with its logo and
font files beside it. A project points at one kit and keeps its own on/off
choices in work/style.json. The same style drives the live preview (CSS) and
the final render (ffmpeg filters + an ASS subtitle file for captions/titles),
so what you approve is what you get.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

from .project import Project

# --- colour grade presets -------------------------------------------------------
# ffmpeg filter chain + a CSS filter that approximates it for the live preview.
GRADES = {
    "natural": {"label": "Natural", "ff": "", "css": "none"},
    "clean-bright": {"label": "Clean & bright",
                     "ff": "eq=brightness=0.04:contrast=1.05:saturation=1.08,curves=all='0/0.02 0.5/0.55 1/1'",
                     "css": "brightness(1.07) contrast(1.05) saturate(1.08)"},
    "warm-film": {"label": "Warm film",
                  "ff": "colorbalance=rs=0.06:gs=0.02:bs=-0.06:rm=0.04:bm=-0.04,eq=contrast=0.96:saturation=0.92,"
                        "curves=all='0/0.05 1/0.96'",
                  "css": "sepia(0.18) saturate(0.95) contrast(0.96) brightness(1.02)"},
    "teal-orange": {"label": "Teal & orange",
                    "ff": "colorbalance=rs=-0.08:bs=0.08:rh=0.08:bh=-0.08,eq=contrast=1.08:saturation=1.12",
                    "css": "contrast(1.08) saturate(1.12) hue-rotate(-6deg)"},
    "moody": {"label": "Moody",
              "ff": "eq=brightness=-0.04:contrast=1.12:saturation=0.78,curves=all='0/0 0.25/0.18 0.75/0.75 1/0.94'",
              "css": "brightness(0.93) contrast(1.12) saturate(0.78)"},
    "punchy": {"label": "Punchy", "ff": "eq=contrast=1.15:saturation=1.3",
               "css": "contrast(1.15) saturate(1.3)"},
    "bw": {"label": "Black & white", "ff": "hue=s=0,eq=contrast=1.1",
           "css": "grayscale(1) contrast(1.1)"},
    "cinematic": {"label": "Cinematic",
                  "ff": "colorbalance=rs=-0.05:bs=0.07:rh=0.07:gh=0.02:bh=-0.06,eq=contrast=1.06:saturation=1.05,"
                        "curves=all='0/0.03 0.25/0.21 0.75/0.80 1/0.97'",
                  "css": "contrast(1.08) saturate(1.05) sepia(0.08) hue-rotate(-4deg)"},
    "golden": {"label": "Golden hour",
               "ff": "colorbalance=rs=0.04:rm=0.07:gm=0.02:bm=-0.07:rh=0.05:bh=-0.04,eq=saturation=1.1:contrast=1.04",
               "css": "sepia(0.22) saturate(1.15) contrast(1.04) brightness(1.03)"},
    "nordic": {"label": "Nordic cool",
               "ff": "colorbalance=bs=0.05:bm=0.04:rm=-0.03,eq=saturation=0.8:contrast=1.05:brightness=0.02",
               "css": "saturate(0.8) contrast(1.05) brightness(1.02) hue-rotate(8deg)"},
    "matte": {"label": "Matte film", "ff": "curves=all='0/0.10 0.5/0.52 1/0.92',eq=saturation=0.9",
              "css": "contrast(0.86) brightness(1.04) saturate(0.9)"},
    "bleach": {"label": "Bleach bypass", "ff": "eq=saturation=0.55:contrast=1.25,curves=all='0/0 0.5/0.47 1/1'",
               "css": "saturate(0.55) contrast(1.25)"},
    "vivid": {"label": "Vivid chrome", "ff": "eq=saturation=1.35:contrast=1.08,colorbalance=rh=0.03:bs=0.03",
              "css": "saturate(1.35) contrast(1.08)"},
}

DEFAULT_KIT = {
    "name": "Untitled kit",
    "logo": None,            # file name inside the kit folder
    "logo_light": None,      # optional version for dark backgrounds
    "colors": {"primary": "#B5B0D6", "secondary": "#2A2A31", "accent": "#E8B04B",
               "text": "#F2F1EE", "background": "#141416"},
    "fonts": {"heading": None, "body": None},   # {"family": ..., "file": ...}
    "voice": {"tone": "", "do": "", "dont": "", "sample": ""},
    "captions": {"style": "box", "position": "bottom", "size": 5.2, "uppercase": False,
                 "highlight": True},
    "titles": {"style": "lower-third"},
    "logo_corner": "top-right",
    "grade": "natural",
    "end_card": {"enabled": True, "text": "", "seconds": 3},
}

DEFAULT_STYLE = {"kit": None, "captions": True, "titles": True, "logo": True,
                 "grade": None, "end_card": True, "color": None}

# Primary colour correction, Resolve-style. Wheels are {x, y, l}: x/y push the
# colour (-1..1 on a hue wheel), l is the wheel's master (luminance) ring.
COLOR_DEFAULT = {"exposure": 0.0, "contrast": 1.0, "saturation": 1.0, "temperature": 0.0, "tint": 0.0,
                 "lift": {"x": 0, "y": 0, "l": 0}, "gamma": {"x": 0, "y": 0, "l": 0},
                 "gain": {"x": 0, "y": 0, "l": 0}}


def _wheel(w: dict | None) -> tuple[list[float], float]:
    import math
    w = w or {}
    x, y = float(w.get("x", 0)), float(w.get("y", 0))
    amt, th = min(1.0, math.hypot(x, y)), math.atan2(y, x)
    return [amt * math.cos(th - k * 2 * math.pi / 3) for k in range(3)], float(w.get("l", 0))


def color_params(c: dict | None) -> dict | None:
    """Per-channel transfer (out = A * in^E + O, in 0..1) plus saturation.
    The editor's live preview uses the same numbers as an SVG filter."""
    if not c:
        return None
    c = {**COLOR_DEFAULT, **c}
    lift, ll = _wheel(c["lift"])
    gam, gl = _wheel(c["gamma"])
    gain, hl = _wheel(c["gain"])
    T, Ti = float(c["temperature"]), float(c["tint"])
    wb = [(1 + 0.18 * T) * (1 + 0.06 * Ti), 1 - 0.12 * Ti, (1 - 0.18 * T) * (1 + 0.06 * Ti)]
    k = float(c["contrast"])
    out = {"A": [], "E": [], "O": [], "S": float(c["saturation"])}
    for i in range(3):
        G = 2 ** float(c["exposure"]) * (1 + 0.5 * hl + 0.25 * gain[i]) * wb[i]
        L = 0.15 * ll + 0.08 * lift[i]
        g = max(0.2, 1 + 0.5 * gl + 0.2 * gam[i])
        out["A"].append(round(k * (1 - L) * G, 5))
        out["E"].append(round(1 / g, 5))
        out["O"].append(round(k * L + 0.5 * (1 - k), 5))
    return out


def is_neutral(c: dict | None) -> bool:
    p = color_params(c)
    return not p or (all(abs(a - 1) < 1e-4 for a in p["A"]) and all(abs(e - 1) < 1e-4 for e in p["E"])
                     and all(abs(o) < 1e-4 for o in p["O"]) and abs(p["S"] - 1) < 1e-4)


def color_ff(c: dict | None) -> str:
    """ffmpeg filters for the colour correction (empty when neutral)."""
    if is_neutral(c):
        return ""
    p = color_params(c)
    lut = ":".join(f"{ch}='clip(255*({p['A'][i]}*pow(val/255,{p['E'][i]})+({p['O'][i]})),0,255)'"
                   for i, ch in enumerate("rgb"))
    s = p["S"]
    mix = (f"colorchannelmixer=rr={0.213 + 0.787 * s:.4f}:rg={0.715 - 0.715 * s:.4f}:rb={0.072 - 0.072 * s:.4f}:"
           f"gr={0.213 - 0.213 * s:.4f}:gg={0.715 + 0.285 * s:.4f}:gb={0.072 - 0.072 * s:.4f}:"
           f"br={0.213 - 0.213 * s:.4f}:bg={0.715 - 0.715 * s:.4f}:bb={0.072 + 0.928 * s:.4f}")
    return f"format=rgb24,lutrgb={lut},{mix}"

FONT_EXT = {".ttf", ".otf", ".ttc"}


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "kit"


def deep_merge(base: dict, over: dict) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Kits:
    def __init__(self, library_root: Path):
        self.root = Path(library_root) / ".brand-kits"
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, kid: str) -> Path:
        p = (self.root / kid).resolve()
        if p.parent != self.root.resolve():
            raise KeyError(kid)
        return p

    def get(self, kid: str | None) -> dict | None:
        if not kid:
            return None
        f = self.path(kid) / "kit.json"
        if not f.exists():
            return None
        kit = deep_merge(DEFAULT_KIT, json.loads(f.read_text()))
        kit["id"] = kid
        return kit

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir()):
            if (d / "kit.json").exists():
                out.append(self.get(d.name))
        return sorted(out, key=lambda k: k.get("updated", 0), reverse=True)

    def save(self, data: dict) -> dict:
        kid = data.get("id") or slug(data.get("name") or "kit")
        if not data.get("id"):
            base, i = kid, 2
            while (self.root / kid).exists():
                kid, i = f"{base}-{i}", i + 1
        d = self.path(kid)
        d.mkdir(parents=True, exist_ok=True)
        current = self.get(kid) or {}
        kit = deep_merge(deep_merge(DEFAULT_KIT, current), {k: v for k, v in data.items() if k != "id"})
        kit["updated"] = time.time()
        kit.pop("id", None)
        (d / "kit.json").write_text(json.dumps(kit, indent=2))
        return self.get(kid)

    def add_file(self, kid: str, src: Path, role: str) -> dict:
        """Copy a logo or font file into the kit (so the kit survives the
        original being moved) and point the kit at it."""
        d = self.path(kid)
        dst = d / f"{role}{src.suffix.lower()}"
        for old in d.glob(f"{role}.*"):
            old.unlink()
        shutil.copy(src, dst)
        if role in ("logo", "logo_light"):
            return self.save({"id": kid, role: dst.name})
        if role in ("font_heading", "font_body"):
            fam = font_family(dst) or src.stem
            return self.save({"id": kid, "fonts": {role.split("_")[1]: {"family": fam, "file": dst.name}}})
        raise ValueError(role)

    def delete(self, kid: str) -> None:
        shutil.rmtree(self.path(kid))


def font_family(path: Path) -> str | None:
    """Family name from a TTF/OTF 'name' table (no extra dependencies)."""
    import struct
    try:
        data = path.read_bytes()
        off = 0
        if data[:4] == b"ttcf":
            off = struct.unpack(">I", data[12:16])[0]
        num = struct.unpack(">H", data[off + 4:off + 6])[0]
        for i in range(num):
            rec = off + 12 + 16 * i
            tag = data[rec:rec + 4]
            if tag == b"name":
                toff = struct.unpack(">I", data[rec + 8:rec + 12])[0]
                count, soff = struct.unpack(">HH", data[toff + 2:toff + 6])
                best = None
                for j in range(count):
                    r = toff + 6 + 12 * j
                    pid, eid, lid, nid, ln, o = struct.unpack(">HHHHHH", data[r:r + 12])
                    if nid in (16, 1):
                        raw = data[toff + soff + o: toff + soff + o + ln]
                        name = raw.decode("utf-16-be" if pid in (0, 3) else "latin-1", "ignore").strip()
                        if name and (best is None or nid == 16):
                            best = name
                return best
    except Exception:
        return None
    return None


def installed_fonts() -> list[dict]:
    """Fonts on this Mac (user, local and system folders), one per family."""
    dirs = [Path.home() / "Library" / "Fonts", Path("/Library/Fonts"), Path("/System/Library/Fonts"),
            Path("/System/Library/Fonts/Supplemental"), Path("/usr/share/fonts")]
    seen = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for f in d.rglob("*"):
            if f.suffix.lower() in FONT_EXT and not f.name.startswith("."):
                fam = font_family(f) or f.stem
                if fam.startswith(".") or fam in seen:
                    continue
                seen[fam] = str(f)
    return [{"family": k, "file": v} for k, v in sorted(seen.items(), key=lambda kv: kv[0].lower())]


# --- project style --------------------------------------------------------------

def project_style(project: Project, kits: Kits | None) -> dict:
    st = deep_merge(DEFAULT_STYLE, project.read_json(project.work / "style.json", {}) or {})
    if not st.get("kit"):
        st["kit"] = project.brief.get("brand_kit")
    kit = kits.get(st["kit"]) if kits and st.get("kit") else None
    if kit:
        kit["_dir"] = str(kits.path(kit["id"]))
        st["kit_dir"] = kit["_dir"]
    st["kit_data"] = kit
    st["grade_used"] = st.get("grade") or (kit or {}).get("grade") or "natural"
    return st


def save_style(project: Project, data: dict) -> dict:
    cur = project.read_json(project.work / "style.json", {}) or {}
    cur.update({k: v for k, v in data.items() if k in DEFAULT_STYLE})
    project.write_json(project.work / "style.json", cur)
    return cur


# --- ASS subtitles: captions + question title cards ------------------------------

def _ass_color(hex_color: str, alpha: int = 0) -> str:
    h = (hex_color or "#FFFFFF").lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _esc(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def caption_lines(edl: list[dict], clips: dict, max_words: int = 7, max_s: float = 3.2) -> list[dict]:
    """Group kept words into short caption lines on the edit's timeline."""
    lines = []
    for piece in edl:
        c = clips[piece["clip"]]
        words = [w for w in c["words"] if piece["in"] <= (w["s"] + w["e"]) / 2 <= piece["out"]
                 and not w.get("filler")]
        cur = []
        for w in words:
            rs = piece["rec_in"] + (w["s"] - piece["in"])
            re_ = piece["rec_in"] + (min(w["e"], piece["out"]) - piece["in"])
            if cur and (len(cur) >= max_words or re_ - cur[0]["s"] > max_s
                        or cur[-1]["w"].rstrip().endswith((".", "?", "!"))):
                lines.append({"s": cur[0]["s"], "e": cur[-1]["e"], "words": cur})
                cur = []
            cur.append({"w": w["w"], "s": rs, "e": re_})
        if cur:
            lines.append({"s": cur[0]["s"], "e": cur[-1]["e"], "words": cur})
    for a, b in zip(lines, lines[1:]):  # hold each line until the next starts (short gaps)
        if 0 < b["s"] - a["e"] < 0.6:
            a["e"] = b["s"]
    return lines


def title_cards(edl: list[dict], clips: dict, questions: list[dict], seconds: float = 3.0) -> list[dict]:
    """A lower-third with the question text at the start of each question's
    first answer in the edit."""
    qtext = {q["id"]: q["text"] for q in questions or []}
    out, last = [], None
    for piece in edl:
        c = clips[piece["clip"]]
        qid = c.get("question_id")
        if qid and qid != last and qid in qtext:
            out.append({"s": piece["rec_in"] + 0.2, "e": piece["rec_in"] + 0.2 + seconds, "text": qtext[qid]})
        last = qid or last
    return out


def build_ass(edl: list[dict], clips: dict, questions: list[dict], style: dict,
              width: int, height: int, texts: list[dict] | None = None) -> str:
    from . import motion
    kit = style.get("kit_data") or DEFAULT_KIT
    col = kit["colors"]
    cap = kit["captions"]
    body = (kit["fonts"].get("body") or {}).get("family") or "Helvetica Neue"
    head = (kit["fonts"].get("heading") or {}).get("family") or body
    unit = min(width, height)  # sizes follow the short side so vertical edits aren't oversized
    tall = height > width * 1.2
    size = round(unit * cap.get("size", 5.2) / 100 * (1.15 if tall else 1))
    box = cap.get("style", "box") == "box"
    align = {"bottom": 2, "middle": 5, "top": 8}.get(cap.get("position", "bottom"), 2)
    # Reels/Shorts cover the bottom fifth with buttons and text: sit captions above that
    margin_v = round(height * ((0.22 if tall else 0.08) if align != 5 else 0))
    styles = [
        # Name, Font, Size, Primary, Secondary, Outline, Back, Bold, Italic, U, S, ScX, ScY, Sp, Ang,
        # BorderStyle, Outline, Shadow, Align, ML, MR, MV, Enc
        f"Style: Caption,{body},{size},{_ass_color(col['text'])},{_ass_color(col['accent'])},"
        f"{_ass_color('#000000', 0x40)},{_ass_color(col['background'], 0x50)},-1,0,0,0,100,100,0,0,"
        f"{4 if box else 1},{round(size * 0.22) if box else max(2, size // 14)},0,{align},"
        f"{width // 10},{width // 10},{margin_v},1",
        f"Style: Title,{head},{round(unit * 0.042 * (1.2 if tall else 1))},{_ass_color(col['text'])},{_ass_color(col['text'])},"
        f"{_ass_color(col['primary'])},{_ass_color(col['secondary'], 0x30)},-1,0,0,0,100,100,1,0,"
        f"3,{round(unit * 0.018)},0,1,{round(width * 0.06)},{width // 10},"
        f"{round(height * ((0.36 if tall else 0.24) if align == 2 else (0.14 if tall else 0.1)))},1",
    ]
    events = []
    if style.get("captions"):
        hl = _ass_color(col["accent"])
        for ln in caption_lines(edl, clips, max_words=4 if tall else 7):
            if cap.get("highlight"):
                # karaoke-style: the spoken word lights up in the accent colour
                parts = []
                for w in ln["words"]:
                    k = max(1, round((w["e"] - w["s"]) * 100))
                    parts.append(f"{{\\kf{k}}}{_esc(w['w'].upper() if cap.get('uppercase') else w['w'])} ")
                text = "".join(parts).strip()
                events.append(f"Dialogue: 0,{_ass_time(ln['s'])},{_ass_time(ln['e'])},Caption,,0,0,0,,"
                              f"{{\\1c{hl}\\2c{_ass_color(col['text'])}}}{text}")
            else:
                t = " ".join(w["w"] for w in ln["words"])
                events.append(f"Dialogue: 0,{_ass_time(ln['s'])},{_ass_time(ln['e'])},Caption,,0,0,0,,"
                              f"{_esc(t.upper() if cap.get('uppercase') else t)}")
    if style.get("titles"):
        for tc in title_cards(edl, clips, questions):
            events.append(f"Dialogue: 1,{_ass_time(tc['s'])},{_ass_time(tc['e'])},Title,,0,0,0,,"
                          f"{{\\fad(250,250)}}{_esc(tc['text'])}")
    if texts:
        styles.append(motion.ASS_STYLE)
        events += motion.ass_events(texts, kit, width, height)
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        *styles, "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        *events, ""])
