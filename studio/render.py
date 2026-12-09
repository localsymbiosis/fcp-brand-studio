"""Render the rough cut to a preview MP4, and export it as FCPXML / EDL for
optional finishing in Final Cut Pro, DaVinci Resolve or Premiere."""
from __future__ import annotations

import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from xml.sax.saxutils import escape

from .project import Project

FADE = 0.012  # seconds of audio fade at every cut, removes clicks


def edit_list(project: Project, rc: dict | None = None) -> list[dict]:
    """Flatten the rough cut into ordered pieces with record (timeline) times."""
    rc = rc or project.read_json(project.roughcut_path)
    media = {m["id"]: m for m in project.read_json(project.media_index_path, [])}
    out, rec = [], 0.0
    for c in rc["clips"]:
        if not c["enabled"]:
            continue
        for a, b in c["pieces"]:
            if b - a <= 0.04:
                continue
            out.append({"clip": c["id"], "media": media[c["media"]], "in": a, "out": b,
                        "rec_in": rec, "rec_out": rec + (b - a)})
            rec += b - a
    return out


def _ff(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])


def render_preview(project: Project, out: Path | None = None, use_proxies: bool = True,
                   height: int = 720, log=print) -> Path:
    edl = edit_list(project)
    if not edl:
        raise ValueError("rough cut has no enabled pieces")
    media_all = {m["id"]: m for m in project.read_json(project.media_index_path, [])}
    out = out or project.work / "renders" / "roughcut_preview.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        parts = []
        for i, p in enumerate(edl):
            m = p["media"]
            src = project.root / (m.get("proxy") if use_proxies and m.get("proxy") else m["path"])
            dur = p["out"] - p["in"]
            part = Path(td) / f"p{i:05d}.mp4"
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{p['in']:.3f}", "-t", f"{dur:.3f}",
                   "-i", str(src)]
            sync = m.get("synced_audio")
            amap = "0:a:0?"
            if sync:
                ext = media_all[sync["media"]]
                a_in = max(0.0, p["in"] - sync["offset"])
                cmd += ["-ss", f"{a_in:.3f}", "-t", f"{dur:.3f}", "-i", str(project.root / ext["path"])]
                amap = "1:a:0"
            af = f"afade=t=in:d={FADE},afade=t=out:st={max(0, dur - FADE):.3f}:d={FADE}"
            cmd += ["-map", "0:v:0", "-map", amap,
                    "-vf", f"scale=-2:'min({height},ih)',fps=30,format=yuv420p",
                    "-af", af + ",aresample=48000", "-ac", "2",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", str(part)]
            _ff(cmd)
            parts.append(part)
        lst = Path(td) / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in parts))
        _ff(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-c", "copy", "-movflags", "+faststart", str(out)])
    log(f"rough cut preview: {out}")
    return out


# --- interchange ----------------------------------------------------------------

def _fps(project: Project) -> Fraction:
    media = project.read_json(project.media_index_path, [])
    fps = next((m.get("fps") for m in media if m.get("fps")), 30)
    known = {23.976: Fraction(24000, 1001), 29.97: Fraction(30000, 1001), 59.94: Fraction(60000, 1001)}
    for k, v in known.items():
        if abs(fps - k) < 0.01:
            return v
    return Fraction(round(fps))


def _rt(seconds: float, fps: Fraction) -> str:
    frames = round(seconds * fps)
    t = Fraction(frames) / fps
    return f"{t.numerator}/{t.denominator}s" if t.denominator != 1 else f"{t.numerator}s"


def export_fcpxml(project: Project, out: Path | None = None, name: str = "Rough Cut") -> Path:
    edl = edit_list(project)
    fps = _fps(project)
    fd = Fraction(1) / fps
    out = out or project.dir("deliverables") / "roughcut.fcpxml"
    used = {}
    for p in edl:
        used.setdefault(p["media"]["id"], p["media"])
    m0 = next(iter(used.values()))
    w, h = m0.get("width") or 1920, m0.get("height") or 1080
    res = [f'<format id="r1" name="FFVideoFormat{h}p{round(float(fps))}" '
           f'frameDuration="{fd.numerator}/{fd.denominator}s" width="{w}" height="{h}"/>']
    ids = {}
    for i, (mid, m) in enumerate(used.items(), start=2):
        ids[mid] = f"r{i}"
        src = (project.root / m["path"]).as_uri()
        res.append(f'<asset id="r{i}" name="{escape(Path(m["path"]).stem)}" start="0s" '
                   f'duration="{_rt(m["duration"], fps)}" hasVideo="1" hasAudio="1" format="r1">'
                   f'<media-rep kind="original-media" src="{escape(src)}"/></asset>')
    spine = []
    for p in edl:
        spine.append(f'<asset-clip ref="{ids[p["media"]["id"]]}" offset="{_rt(p["rec_in"], fps)}" '
                     f'name="{escape(p["clip"])}" start="{_rt(p["in"], fps)}" '
                     f'duration="{_rt(p["out"] - p["in"], fps)}" format="r1" tcFormat="NDF"/>')
    total = edl[-1]["rec_out"]
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
  <resources>
    {chr(10).join('    ' + r for r in res).strip()}
  </resources>
  <library>
    <event name="{escape(name)}">
      <project name="{escape(name)}">
        <sequence format="r1" duration="{_rt(total, fps)}" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">
          <spine>
            {chr(10).join('            ' + s for s in spine).strip()}
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml)
    return out


def _tc(seconds: float, fps: int) -> str:
    f = round(seconds * fps)
    return f"{f // (3600 * fps):02d}:{f // (60 * fps) % 60:02d}:{f // fps % 60:02d}:{f % fps:02d}"


def export_edl(project: Project, out: Path | None = None, title: str = "ROUGH CUT") -> Path:
    edl = edit_list(project)
    fps = round(float(_fps(project)))
    out = out or project.dir("deliverables") / "roughcut.edl"
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    for i, p in enumerate(edl, start=1):
        reel = Path(p["media"]["path"]).stem[:32].replace(" ", "_")
        lines.append(f"{i:03d}  {reel:<8} AA/V  C        {_tc(p['in'], fps)} {_tc(p['out'], fps)} "
                     f"{_tc(p['rec_in'] + 3600, fps)} {_tc(p['rec_out'] + 3600, fps)}")
        lines.append(f"* FROM CLIP NAME: {Path(p['media']['path']).name}")
        lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return out
