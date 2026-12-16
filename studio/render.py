"""Render the rough cut to a preview MP4, and export it as FCPXML / EDL for
optional finishing in Final Cut Pro, DaVinci Resolve or Premiere."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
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


def _rate(fps) -> Fraction:
    """Exact frame rate: 23.976 is 24000/1001, 29.97 is 30000/1001 and so on."""
    fps = float(fps or 30)
    for k, v in {23.976: Fraction(24000, 1001), 29.97: Fraction(30000, 1001),
                 47.952: Fraction(48000, 1001), 59.94: Fraction(60000, 1001),
                 119.88: Fraction(120000, 1001)}.items():
        if abs(fps - k) < 0.01:
            return v
    return Fraction(fps).limit_denominator(1001)


def _frac(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}s" if f.denominator != 1 else f"{f.numerator}s"


def _src(project: Project, rel: str | Path) -> str:
    # the real file behind the project's link, so Final Cut finds the original
    return (project.root / rel).resolve().as_uri()


def export_fcpxml(project: Project, out: Path | None = None, name: str = "Rough Cut") -> Path:
    """The cut as an FCPXML 1.10 project for Final Cut Pro: the clips in order,
    each with its own exact frame size and rate, clip sound muted where obCINE
    mutes it, and the song as a connected audio clip under the edit."""
    edl = edit_list(project)
    if not edl:
        raise ValueError("rough cut has no enabled pieces")
    fps = _fps(project)
    rc = project.read_json(project.roughcut_path) or {}
    from . import music as mu
    try:
        sound = mu.load_sound(project)
    except Exception:  # noqa: BLE001 - no sound settings: export the picture cut only
        sound = {}
    try:
        modes = [p["mode"] for p in mu.plan_audio(project, edl, rc, sound, voice_ok=False)] if sound else []
    except Exception:  # noqa: BLE001
        modes = []
    out = out or project.dir("deliverables") / "roughcut.fcpxml"
    used = {}
    for p in edl:
        used.setdefault(p["media"]["id"], p["media"])
    m0 = next((m for m in used.values() if m.get("width")), next(iter(used.values())))
    sw, sh = m0.get("width") or 1920, m0.get("height") or 1080
    if m0.get("fps"):
        fps = _rate(m0["fps"])  # the sequence takes the first clip's size and rate, like Final Cut does
    fd = 1 / fps
    formats = {(sw, sh, fps): "r1"}
    res = [f'<format id="r1" frameDuration="{_frac(fd)}" width="{sw}" height="{sh}"/>']
    ids = {}
    for m in used.values():
        if m.get("has_video", True) and m.get("width"):
            key = (m["width"], m["height"], _rate(m.get("fps")))
            if key not in formats:
                formats[key] = f"r{len(formats) + 1}"
                res.append(f'<format id="{formats[key]}" frameDuration="{_frac(1 / key[2])}" '
                           f'width="{key[0]}" height="{key[1]}"/>')
    n = len(formats)
    for mid, m in used.items():
        n += 1
        ids[mid] = f"r{n}"
        video = bool(m.get("has_video", True) and m.get("width"))
        fmt = f' format="{formats[(m["width"], m["height"], _rate(m.get("fps")))]}"' if video else ""
        rate = _rate(m.get("fps")) if video else fps
        res.append(f'<asset id="r{n}" name="{escape(Path(m["path"]).stem)}" start="0s" '
                   f'duration="{_rt(m.get("duration") or 0, rate)}" hasVideo="{int(video)}" '
                   f'hasAudio="{int(bool(m.get("has_audio", True)))}"{fmt} audioSources="1" audioChannels="2" '
                   f'audioRate="{int(m.get("sample_rate") or 48000)}">'
                   f'<media-rep kind="original-media" src="{escape(_src(project, m["path"]))}"/></asset>')
    song = None
    track = sound.get("track") or {}
    total = edl[-1]["rec_out"]
    mix_music = (sound.get("mix") or {}).get("music") or {}
    if track.get("file") and sound.get("music", True) is not False and not mix_music.get("mute"):
        path = mu.music_dir(project) / track["file"]
        if path.exists():
            start, off, ln = mu.music_span(sound, total, float(track.get("duration") or 0) or None)
            if ln > 0.05:
                n += 1
                song = {"id": f"r{n}", "start": start, "off": off, "len": ln}
                res.append(f'<asset id="r{n}" name="{escape(Path(track["file"]).stem)}" start="0s" '
                           f'duration="{_rt(float(track.get("duration") or off + ln), fps)}" hasVideo="0" '
                           f'hasAudio="1" audioSources="1" audioChannels="2" audioRate="48000">'
                           f'<media-rep kind="original-media" src="{escape(path.resolve().as_uri())}"/></asset>')
    spine = []
    for i, p in enumerate(edl):
        m = p["media"]
        inner = []
        if i < len(modes) and modes[i] == "mute" and m.get("has_audio", True):
            inner.append('<adjust-volume amount="-96dB"/>')
        if song and p["rec_in"] <= song["start"] < p["rec_out"]:
            # the song hangs off the clip playing where it starts, on the lane below
            at = p["in"] + (song["start"] - p["rec_in"])
            inner.append(f'<asset-clip ref="{song["id"]}" lane="-1" offset="{_rt(at, fps)}" '
                         f'name="Music" start="{_rt(song["off"], fps)}" duration="{_rt(song["len"], fps)}" '
                         f'audioRole="music"/>')
            song = None
        video = bool(m.get("has_video", True) and m.get("width"))
        fmt = f' format="{formats[(m["width"], m["height"], _rate(m.get("fps")))]}"' if video else ""
        spine.append(f'<asset-clip ref="{ids[m["id"]]}" offset="{_rt(p["rec_in"], fps)}" '
                     f'name="{escape(p["clip"])}" start="{_rt(p["in"], fps)}" '
                     f'duration="{_rt(p["out"] - p["in"], fps)}"{fmt} tcFormat="NDF">'
                     + "".join(inner) + '</asset-clip>')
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


# --- final export (brand kit applied) ---------------------------------------------

RES = {"2160": 2160, "1080": 1080, "720": 720}
BITRATE = {2160: 40, 1080: 12, 720: 6}  # Mbit/s for "high"; "standard" is 60%


def _run_progress(cmd: list[str], total: float, cb=None, cwd=None) -> None:
    """Run ffmpeg reporting progress (0..1) from its -progress output."""
    from .ingest import low_priority
    p = subprocess.Popen(low_priority(cmd[:1] + ["-progress", "pipe:1", "-nostats"] + cmd[1:]),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd)
    for line in p.stdout:
        if cb and line.startswith("out_time_us=") and total:
            try:
                cb(min(1.0, int(line.split("=")[1]) / 1e6 / total))
            except ValueError:
                pass
    err = p.stderr.read()
    if p.wait() != 0:
        raise RuntimeError(err[-2000:])


def _video_encoder(fmt: str, height: int, quality: str) -> list[str]:
    from .ingest import hw_encoder
    hw = hw_encoder()
    if fmt == "prores":
        enc = "prores_videotoolbox" if hw else "prores_ks"
        args = ["-c:v", enc, "-profile:v", "3" if quality == "high" else "2"]
        return args + (["-pix_fmt", "yuv422p10le"] if enc == "prores_ks" else [])
    mb = BITRATE.get(height, 12) * (1.0 if quality == "high" else 0.6)
    if hw:
        return ["-c:v", hw, "-b:v", f"{mb:.0f}M", "-maxrate", f"{mb * 1.5:.0f}M", "-pix_fmt", "yuv420p",
                "-profile:v", "high"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "17" if quality == "high" else "21",
            "-pix_fmt", "yuv420p"]


def render_final(project: Project, style: dict, opts: dict | None = None, progress=None,
                 log=print, rc: dict | None = None) -> Path:
    """Full-quality render from the original footage with the brand kit applied:
    colour grade, captions, question titles, logo and end card."""
    from . import styles as st
    opts = {"format": "mp4", "resolution": "1080", "quality": "high", "captions": True,
            "audio": True, **(opts or {})}
    rc = rc or project.read_json(project.roughcut_path)
    edl = edit_list(project, rc)
    if not edl:
        raise ValueError("The cut is empty.")
    media_all = {m["id"]: m for m in project.read_json(project.media_index_path, [])}
    clips = {c["id"]: c for c in rc["clips"]}
    kit = style.get("kit_data")
    from . import analyze as an
    short = RES.get(str(opts["resolution"]), 1080)
    src0 = edl[0]["media"]
    aspect_name = opts.get("aspect") or "source"
    if aspect_name in an.ASPECTS:
        target = an.ASPECTS[aspect_name]
    else:
        target = (src0.get("width") or 16) / (src0.get("height") or 9)
    if target >= 1:
        H, W = short, int(round(short * target / 2) * 2)
    else:
        W, H = short, int(round(short / target / 2) * 2)
    frames = an.framing(project, edl, aspect_name, rc=rc) if aspect_name in an.ASPECTS else []
    from . import music as mu
    sound = mu.load_sound(project)
    # the dialogue is always rebuilt as one crossfaded track (plus any music,
    # effects and voice-overs), so cuts never click or chop
    use_mix = bool(opts.get("audio", True))
    if not opts.get("music", True):
        sound = dict(sound, track=None, sfx=[], whoosh=False)
    from . import edit as ed
    look = ed.resolve(sound, project.brief)
    if opts.get("transitions") is False:
        look = dict(look, xfade=None)
    if opts.get("motion") is False:
        look = dict(look, punch=1.0, push=0.0)
    eplan = ed.plan(edl, clips, look)
    fps = min(60, round(src0.get("fps") or 30))
    grade = st.GRADES.get(style.get("grade_used") or "natural", st.GRADES["natural"])["ff"]
    total = edl[-1]["rec_out"]
    end_s = float((kit or {}).get("end_card", {}).get("seconds", 3)) if (kit and style.get("end_card")) else 0
    title = re.sub(r"[^\w\- ]+", "", project.brief.get("title") or project.root.name).strip() or "Edit"
    ext = "mov" if opts["format"] in ("mov", "prores") else "mp4"
    if opts.get("name"):
        title = re.sub(r"[^\w\-(). ]+", "", str(opts["name"])).strip() or title
        out = project.dir("deliverables") / f"{title}.{ext}"
    else:
        out = project.dir("deliverables") / f"{title} - {time.strftime('%Y-%m-%d %H%M')}.{ext}"
    out.parent.mkdir(parents=True, exist_ok=True)
    weight_parts = 0.6
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        parts = []
        for i, p in enumerate(edl):
            m = p["media"]
            dur = p["out"] - p["in"]
            pl = eplan[i]
            # a piece followed by a transition runs on under it (handle)
            tail = eplan[i + 1]["tdur"] if i + 1 < len(edl) and eplan[i + 1]["trans"] else 0.0
            span = dur + tail
            part = tdp / f"p{i:05d}.mov"
            src_aspect = (m.get("width") or 16) / (m.get("height") or 9)
            geo: list[str] = []
            fit = [f"scale={W}:{H}:force_original_aspect_ratio=decrease", f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"]
            if frames and frames[i].get("wide"):
                # the whole frame, over a soft blurred copy of itself
                geo = []
                fit = [f"split[wa][wb];[wa]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                       f"boxblur=30:2,eq=brightness=-0.15[wbg];[wb]scale={W}:{H}:force_original_aspect_ratio=decrease[wfg];"
                       f"[wbg][wfg]overlay=(W-w)/2:(H-h)/2"]
            elif frames and frames[i]["crop_w"] < 0.999:
                # reframe: a moving crop that keeps the subject in shot
                cx = an.crop_expr(frames[i]["keys"], p["in"])
                geo = [f"crop=w='2*trunc(ih*{target:.5f}/2)':h=ih:x='max(0,min(iw-ow,({cx})*iw-ow/2))':y=0"]
                fit = [f"scale={W}:{H}"]
            elif aspect_name in an.ASPECTS and src_aspect < target * 0.999:
                geo = [f"crop=w=iw:h='2*trunc(iw/{target:.5f}/2)':y='(ih-oh)*0.4'"]
                fit = [f"scale={W}:{H}"]
            elif abs(src_aspect - target) < 0.01:
                fit = [f"scale={W}:{H}"]
            # camera motion: punch-in on jump cuts (cropped from the full-res
            # source, so it stays sharp) and a slow push-in on longer shots
            # a punch-in is cropped from the source: never enlarge it past what the
            # source can give (that's what made footage look soft)
            src_short = min(m.get("width") or W, m.get("height") or H) or min(W, H)
            zmax = max(1.05, src_short / min(W, H))
            pre, post = ed.zoom_filters(min(pl["zoom"], zmax), pl["push"], span, W, H, pl.get("pulses") or (),
                                         pl.get("cut"), pl.get("drift") or 1)
            vf = geo + pre + fit + post + [f"fps={fps}"]
            if grade:
                vf.append(grade)
            cc = st.color_ff(style.get("color"))
            if cc:
                vf.append(cc)
            if tail:
                vf.append(f"tpad=stop_mode=clone:stop_duration={tail:.3f}")
            vf.append("format=yuv420p")
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{p['in']:.3f}", "-t", f"{span:.3f}",
                   "-i", str(project.root / m["path"]),
                   "-map", "0:v:0", "-vf", ",".join(vf), "-t", f"{span:.3f}", "-an",
                   "-c:v", "prores_ks", "-profile:v", "0", str(part)]
            _ff_low(cmd)
            parts.append(part)
            if progress:
                progress(weight_parts * (i + 1) / len(edl))
        # group the pieces into segments that join with a transition
        segs: list[list[Path]] = [[]]
        joins: list[tuple[str, float]] = []
        for i, part in enumerate(parts):
            if i and eplan[i]["trans"]:
                segs.append([])
                joins.append((eplan[i]["trans"], eplan[i]["tdur"]))
            segs[-1].append(part)
        if end_s:
            segs[-1].append(_end_card(project, kit, tdp, W, H, fps, end_s, st))
        seg_files = []
        for k, seg in enumerate(segs):
            lst = tdp / f"seg{k:03d}.txt"
            lst.write_text("".join(f"file '{x.name}'\n" for x in seg))
            if len(segs) == 1:
                seg_files.append(lst)
                break
            sf = tdp / f"seg{k:03d}.mov"
            _ff_low(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst.name, "-c", "copy",
                     sf.name], cwd=td)
            seg_files.append(sf)
        inputs: list[str] = []
        filters = []
        if len(seg_files) == 1:
            inputs += ["-f", "concat", "-safe", "0", "-i", seg_files[0].name]
            chain = "[0:v]"
        else:
            for sf in seg_files:
                inputs += ["-i", sf.name]
            acc = 0.0
            chain = "[0:v]"
            for k, (trans, d) in enumerate(joins):
                acc += _duration(tdp / seg_files[k].name) - (joins[k - 1][1] if k else 0.0)
                lab = f"[x{k}]"
                filters.append(f"{chain}[{k + 1}:v]xfade=transition={trans}:duration={d:.3f}:"
                               f"offset={max(0.0, acc - d):.3f}{lab}")
                chain = lab
        n_in = inputs.count("-i")
        fin = ed.FINISHES.get(sound.get("finish") or "clean", ("", ""))[1] if opts.get("finish", True) else ""
        if fin:  # finishing look over the whole picture (grain, vignette, glow)
            filters.append(f"{chain}{fin}[fin]")
            chain = "[fin]"
        # final pass: logo + captions/titles over the joined cut
        logo_file = None
        if kit and style.get("logo") and (kit.get("logo_light") or kit.get("logo")):
            logo_file = Path(style["kit_dir"]) / (kit.get("logo_light") or kit.get("logo"))
        if logo_file and logo_file.exists():
            inputs += ["-loop", "1", "-i", str(logo_file)]
            lw = int(W * 0.11)
            corner = kit.get("logo_corner", "top-right")
            mx, my = int(W * 0.035), int(H * 0.05)
            x = f"W-w-{mx}" if "right" in corner else str(mx)
            y = f"H-h-{my}" if "bottom" in corner else str(my)
            filters.append(f"[{n_in}:v]scale={lw}:-1,format=rgba,colorchannelmixer=aa=0.85[lg]")
            filters.append(f"{chain}[lg]overlay={x}:{y}:shortest=1:enable='lt(t,{total:.3f})'[v1]")
            chain = "[v1]"
            n_in += 1
        from . import motion
        texts = motion.load_texts(project) if opts.get("texts", True) else []
        if opts.get("captions") or style.get("titles") or texts:
            s2 = dict(style, captions=bool(opts.get("captions") and style.get("captions")))
            (tdp / "subs.ass").write_text(st.build_ass(edl, clips, rc.get("questions") or [], s2, W, H,
                                                       texts=texts))
            fontsdir = ""
            if style.get("kit_dir") and Path(style["kit_dir"]).is_dir():
                (tdp / "fonts").mkdir()
                for f in Path(style["kit_dir"]).iterdir():
                    if f.suffix.lower() in st.FONT_EXT:
                        shutil.copy(f, tdp / "fonts" / f.name)
                fontsdir = ":fontsdir=fonts"
            filters.append(f"{chain}ass=subs.ass{fontsdir}[v2]")
            chain = "[v2]"
        if use_mix:
            mix = mu.build_mix(project, edl, rc, sound, tdp / "mix.wav", tail=end_s, final=True, log=log)
            inputs += ["-i", str(mix)]
        cmd = ["ffmpeg", "-y", "-v", "error", *inputs]
        if filters:
            cmd += ["-filter_complex", ";".join(filters), "-map", chain]
        else:
            cmd += ["-map", "0:v"]
        if use_mix:
            a_idx = inputs.count("-i") - 1
            cmd += ["-map", f"{a_idx}:a?", "-c:a", "aac" if ext == "mp4" else "pcm_s16le", "-b:a", "256k"]
        cmd += _video_encoder(opts["format"], H, opts["quality"])
        if ext == "mp4":
            cmd += ["-movflags", "+faststart"]
        cmd += ["-r", str(fps), "-t", f"{total + end_s:.3f}", str(out)]
        _run_progress(cmd, total + end_s,
                      (lambda f: progress(weight_parts + (1 - weight_parts) * f)) if progress else None, cwd=td)
    log(f"exported {out}")
    return out


def _ff_low(cmd, cwd=None):
    from .ingest import low_priority
    r = subprocess.run(low_priority(cmd), capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])


def _end_card(project, kit, tdp: Path, W: int, H: int, fps: int, seconds: float, st) -> Path:
    col = kit["colors"]
    out = tdp / "zz_end.mov"
    logo = None
    for key in ("logo_light", "logo"):
        if kit.get(key):
            f = Path(project_kit_dir(kit)) / kit[key]
            if f.exists():
                logo = f
                break
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
           "-i", f"color=c={col['background'].lstrip('#') and '0x' + col['background'].lstrip('#')}:s={W}x{H}:r={fps}:d={seconds}",
           "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={seconds}"]
    fc = "[0:v]null[b]"
    if logo:
        cmd += ["-loop", "1", "-t", f"{seconds}", "-i", str(logo)]
        fc = (f"[2:v]scale=-1:{int(H * 0.22)},format=rgba[l];"
              f"[0:v][l]overlay=(W-w)/2:(H-h)/2-{int(H * 0.04)}:shortest=1[b]")
    text = (kit.get("end_card") or {}).get("text") or ""
    fade = f"fade=t=in:st=0:d=0.4,fade=t=out:st={max(0, seconds - 0.5):.2f}:d=0.5"
    if text:
        ff = (kit["fonts"].get("heading") or {}).get("file")
        fontfile = f":fontfile='{Path(project_kit_dir(kit)) / ff}'" if ff else ""
        safe = text.replace("'", "’").replace(":", "\\:")
        fc += (f";[b]drawtext=text='{safe}'{fontfile}:fontcolor=0x{col['text'].lstrip('#')}:"
               f"fontsize={int(H * 0.045)}:x=(w-text_w)/2:y=h*0.7[b2];[b2]{fade},format=yuv420p[v]")
    else:
        fc += f";[b]{fade},format=yuv420p[v]"
    cmd += ["-filter_complex", fc, "-map", "[v]", "-an", "-c:v", "prores_ks", "-profile:v", "0",
            "-t", f"{seconds}", str(out)]
    _ff_low(cmd)
    return out


def _duration(path: Path) -> float:
    """Exact length of a rendered file (ffprobe), for transition offsets."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        r = subprocess.run(["ffmpeg", "-i", str(path)], capture_output=True, text=True)
        mt = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
        return int(mt[1]) * 3600 + int(mt[2]) * 60 + float(mt[3]) if mt else 0.0


def project_kit_dir(kit: dict) -> str:
    return kit.get("_dir", "")
