"""Record studio: live camera takes (built-in camera, iPhone or an HDMI capture
card), talking head over footage / stills / text, voiceovers on the edit, and
slideshows built from still images.

The browser composites and records (what you see is what you get); this module
turns uploads into project media, adds them to the cut and keeps the
voiceover list used by the sound mix."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from .project import Project

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".gif", ".tif", ".tiff", ".bmp"}
UPLOAD_EXT = {"video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm", "audio/mp4": ".m4a",
              "audio/webm": ".webm", "audio/ogg": ".ogg", "audio/wav": ".wav", "audio/x-wav": ".wav",
              "audio/mpeg": ".mp3", "image/png": ".png", "image/jpeg": ".jpg"}
MAX_UPLOAD = 8 << 30  # 8 GB

# Background removal model + runtime, fetched once on first use and kept on the Mac.
MP_VERSION = "1.3.0"
VENDOR_FILES = {
    "vision_bundle.mjs": f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MP_VERSION}/vision_bundle.mjs",
    "wasm/vision_wasm_internal.js":
        f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MP_VERSION}/wasm/vision_wasm_internal.js",
    "wasm/vision_wasm_internal.wasm":
        f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MP_VERSION}/wasm/vision_wasm_internal.wasm",
    "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                               "selfie_segmenter/float16/latest/selfie_segmenter.tflite",
}


def vendor_dir() -> Path:
    if os.environ.get("STUDIO_VENDOR"):
        return Path(os.environ["STUDIO_VENDOR"])
    from .analyze import SUPPORT
    return SUPPORT / "vendor" / f"mediapipe-{MP_VERSION}"


def vendor_file(name: str) -> Path | None:
    """Local copy of a background-removal file, downloading it the first time."""
    if name not in VENDOR_FILES:
        return None
    f = vendor_dir() / name
    if f.is_file() and f.stat().st_size > 0:
        return f
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f.suffix + ".part")
    with urllib.request.urlopen(VENDOR_FILES[name], timeout=120) as r, open(tmp, "wb") as out:
        shutil.copyfileobj(r, out, 1 << 20)
    tmp.replace(f)
    return f


# --- files -------------------------------------------------------------------

def stills_dir(p: Project) -> Path:
    d = p.dir("references") / "stills"
    d.mkdir(parents=True, exist_ok=True)
    return d


def vo_dir(p: Project) -> Path:
    d = p.work / "voiceover"
    d.mkdir(parents=True, exist_ok=True)
    return d


def safe_name(name: str, default: str = "file") -> str:
    stem = re.sub(r"[^\w\- .]+", "", Path(name or "").stem).strip(" .")[:60] or default
    return stem


def unique(path: Path) -> Path:
    n, out = 2, path
    while out.exists():
        out = path.with_name(f"{path.stem} {n}{path.suffix}")
        n += 1
    return out


def receive(rfile, length: int, dst: Path) -> Path:
    """Stream an upload body to disk without holding it in memory."""
    if length <= 0:
        raise ValueError("empty upload")
    if length > MAX_UPLOAD:
        raise ValueError("upload too large")
    dst.parent.mkdir(parents=True, exist_ok=True)
    left = length
    with open(dst, "wb") as f:
        while left > 0:
            chunk = rfile.read(min(1 << 20, left))
            if not chunk:
                break
            f.write(chunk)
            left -= len(chunk)
    if left:
        dst.unlink(missing_ok=True)
        raise ValueError("upload interrupted")
    return dst


def list_stills(p: Project) -> list[dict]:
    d = stills_dir(p)
    out = []
    for f in sorted(d.iterdir(), key=lambda x: x.stat().st_mtime):
        if f.is_file() and f.suffix.lower() in IMAGE_EXT and not f.name.startswith("."):
            out.append({"name": f.name, "url": "stills/" + f.name, "cutout": f.stem.endswith("cutout")})
    return out


def add_still(p: Project, src: Path, name: str) -> dict:
    """Keep an uploaded image; HEIC (iPhone photos) becomes JPEG so browsers show it."""
    stem = safe_name(name, "Still")
    ext = Path(name or "").suffix.lower() or src.suffix.lower()
    if ext not in IMAGE_EXT:
        raise ValueError("That isn't an image file.")
    if ext in (".heic", ".heif", ".tif", ".tiff", ".bmp"):
        dst = unique(stills_dir(p) / f"{stem}.jpg")
        if shutil.which("sips"):
            subprocess.run(["sips", "-s", "format", "jpeg", str(src), "--out", str(dst)],
                           check=True, capture_output=True)
        else:
            _ff(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-frames:v", "1", "-q:v", "2", str(dst)])
        src.unlink(missing_ok=True)
    else:
        dst = unique(stills_dir(p) / f"{stem}{ext}")
        shutil.move(str(src), dst)
    return {"name": dst.name, "url": "stills/" + dst.name}


def cutout_still(p: Project, src: Path, name: str) -> dict:
    """Person cut-out of a camera frame with Apple Vision (sharper edges than the
    live preview). Falls back to the browser's own cut-out when unavailable."""
    from . import analyze
    dst = unique(stills_dir(p) / f"{safe_name(name, 'Selfie')} cutout.png")
    analyze.run_helper("cutout", str(src), str(dst), timeout=60)
    if not dst.exists():
        raise RuntimeError("cut-out failed")
    return {"name": dst.name, "url": "stills/" + dst.name}


# --- video ---------------------------------------------------------------------

def _ff(cmd: list[str]) -> None:
    from .ingest import low_priority
    r = subprocess.run(low_priority(cmd), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])


def _h264(quality_crf: int = 18) -> list[str]:
    from .ingest import hw_encoder
    if hw_encoder():
        return ["-c:v", "h264_videotoolbox", "-b:v", "14M", "-allow_sw", "1"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(quality_crf)]


def finish_take(p: Project, upload: Path, name: str = "") -> Path:
    """Browser recording (WebM or MP4, variable frame rate) -> constant 30 fps
    H.264/AAC MP4 in raw/recordings, always with an audio track so it joins
    cleanly with other clips."""
    from .ingest import probe
    info = probe(upload)
    dst = unique(p.dir("raw") / "recordings" / f"{safe_name(name, 'Take')} {time.strftime('%Y-%m-%d %H%M%S')}.mp4")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(upload),
           "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
           "-map", "0:v:0", "-map", "0:a:0" if info.get("has_audio") else "1:a:0",
           "-vf", "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", "-shortest",
           *_h264(), "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(dst)]
    _ff(cmd)
    upload.unlink(missing_ok=True)
    return dst


def slideshow(p: Project, names: list[str], seconds: float = 4.0, zoom: bool = True,
              aspect: str = "16:9", title: str = "Slideshow") -> Path:
    """A video from still images: each fills the frame over a soft blurred copy
    of itself, with a slow push-in and short fades between slides."""
    W, H = (1080, 1920) if aspect == "9:16" else (1080, 1080) if aspect == "1:1" else (1920, 1080)
    seconds = max(1.0, min(30.0, float(seconds)))
    files = []
    for n in names:
        f = stills_dir(p) / Path(n).name
        if f.is_file():
            files.append(f)
    if not files:
        raise ValueError("Choose at least one image.")
    dst = unique(p.dir("raw") / "slides" / f"{safe_name(title, 'Slideshow')} {time.strftime('%Y-%m-%d %H%M%S')}.mp4")
    dst.parent.mkdir(parents=True, exist_ok=True)
    inputs, fc, outs = [], [], []
    fade = min(0.4, seconds / 4)
    for i, f in enumerate(files):
        inputs += ["-loop", "1", "-framerate", "30", "-t", f"{seconds:.3f}", "-i", str(f)]
        push = (f",scale=w='trunc({W}*(1+0.05*t/{seconds:.3f})/2)*2':h=-2:eval=frame,crop={W}:{H}"
                if zoom else "")
        fc.append(f"[{i}:v]format=rgba,split[a{i}][b{i}];"
                  f"[a{i}]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                  f"boxblur=24:2,eq=brightness=-0.12[bg{i}];"
                  f"[b{i}]scale={int(W * 0.94)}:{int(H * 0.94)}:force_original_aspect_ratio=decrease[fg{i}];"
                  f"[bg{i}][fg{i}]overlay=(W-w)/2:(H-h)/2{push},setsar=1,fps=30,format=yuv420p,"
                  f"fade=t=in:st=0:d={fade:.2f},fade=t=out:st={seconds - fade:.3f}:d={fade:.2f}[v{i}]")
        outs.append(f"[v{i}]")
    fc.append(f"{''.join(outs)}concat=n={len(outs)}:v=1:a=0[v]")
    total = seconds * len(files)
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-f", "lavfi", "-t", f"{total:.3f}",
           "-i", "anullsrc=r=48000:cl=stereo", "-filter_complex", ";".join(fc),
           "-map", "[v]", "-map", f"{len(files)}:a", *_h264(), "-c:a", "aac", "-b:a", "128k",
           "-t", f"{total:.3f}", "-movflags", "+faststart", str(dst)]
    _ff(cmd)
    return dst


def add_to_cut(p: Project, file: Path, after: str | None = None, transcribe: bool = True, log=print) -> dict:
    """Ingest a new recording/slideshow and put it in the cut (after the given
    clip, or at the end), transcribed so captions work."""
    from .ingest import ingest, media_id
    rel = str(file.relative_to(p.root))
    ingest(p, log=log)
    mid = media_id(rel)
    m = next((x for x in p.read_json(p.media_index_path, []) if x["id"] == mid), None)
    if not m:
        raise RuntimeError("the new clip was not picked up")
    words = []
    if transcribe and m.get("wav"):
        try:
            from . import transcribe as tr
            backend, model = tr.best_backend(quiet=True)
            res = tr.transcribe(p, model=model, backend=backend, log=log)
            words = (res.get(mid) or {}).get("words") or []
        except Exception as e:  # noqa: BLE001 - captions are optional
            log(f"transcription skipped for {rel}: {e}")
    dur = float(m.get("duration") or 0)
    rc = p.read_json(p.roughcut_path) or {"clips": [], "questions": []}
    clip = {"id": f"{mid}-{int(time.time()) % 100000:05d}", "media": mid, "kind": "recording",
            "question_id": None, "objectives": [], "enabled": True, "start": 0.0, "end": round(dur, 3),
            "text": " ".join(w.get("w", "") for w in words).strip() or Path(rel).stem,
            "words": words, "pieces": [[0.0, round(max(0.1, dur - 0.02), 3)]], "added": True}
    idx = next((i + 1 for i, c in enumerate(rc["clips"]) if c["id"] == after), len(rc["clips"]))
    rc["clips"].insert(idx, clip)
    if rc.get("approved"):
        rc["approved"] = False
    p.write_json(p.roughcut_path, rc)
    return clip


# --- voiceover -------------------------------------------------------------------

def add_voiceover(p: Project, upload: Path, at: float) -> dict:
    from . import music as mu
    from .ingest import probe
    vid = f"vo{int(time.time() * 1000)}"
    dst = vo_dir(p) / f"{vid}.wav"
    _ff(["ffmpeg", "-y", "-v", "error", "-i", str(upload), "-vn", "-ac", "1", "-ar", "48000",
         "-af", "highpass=f=70", "-c:a", "pcm_s16le", str(dst)])
    upload.unlink(missing_ok=True)
    dur = float(probe(dst).get("duration") or 0)
    vo = {"id": vid, "file": dst.name, "at": round(max(0.0, float(at)), 3), "dur": round(dur, 3), "db": 0.0}
    snd = mu.load_sound(p)
    mu.save_sound(p, {"voiceovers": [*(snd.get("voiceovers") or []), vo]})
    return vo


def update_voiceover(p: Project, vid: str, data: dict) -> list[dict]:
    from . import music as mu
    vos = list(mu.load_sound(p).get("voiceovers") or [])
    keep = []
    for v in vos:
        if v["id"] == vid:
            if data.get("delete"):
                (vo_dir(p) / v["file"]).unlink(missing_ok=True)
                continue
            if "db" in data:
                v["db"] = max(-30.0, min(12.0, float(data["db"])))
            if "at" in data:
                v["at"] = max(0.0, float(data["at"]))
        keep.append(v)
    mu.save_sound(p, {"voiceovers": keep})
    return keep


def mix_voiceovers(p: Project, vos: list[dict], dialogue: Path, length: float, sr: int, out: Path) -> Path:
    """Lay voiceovers over the dialogue track so the voice channel, and the
    music ducking, treat them like any other speech."""
    files = [(v, vo_dir(p) / v["file"]) for v in vos or []]
    files = [(v, f) for v, f in files if f.exists() and float(v.get("at", 0)) < length]
    if not files:
        return dialogue
    inputs, fc, mixes = ["-i", str(dialogue)], [], ["[0:a]"]
    for i, (v, f) in enumerate(files, 1):
        inputs += ["-i", str(f)]
        ms = int(float(v.get("at", 0)) * 1000)
        fc.append(f"[{i}:a]aresample={sr},aformat=channel_layouts=stereo,volume={float(v.get('db', 0)):.1f}dB,"
                  f"adelay={ms}|{ms}[vo{i}]")
        mixes.append(f"[vo{i}]")
    fc.append(f"{''.join(mixes)}amix=inputs={len(mixes)}:normalize=0:duration=first,"
              f"apad=whole_dur={length:.3f},atrim=end={length:.3f}[out]")
    _ff(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(fc), "-map", "[out]",
         "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", str(out)])
    return out
