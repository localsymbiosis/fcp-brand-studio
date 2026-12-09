"""Stage 1: ingest. Scan raw/ and broll/, probe every file, build browser
proxies and 16 kHz mono WAVs for transcription, and sync separate audio
recordings to camera clips (clap test or any shared sound)."""
from __future__ import annotations

import functools
import hashlib
import json
import platform
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .project import AUDIO_EXT, VIDEO_EXT, Project

ENV_RATE = 200  # envelope samples per second used for sync


QUIET = {"on": True}  # set per run from the brief's "performance" setting


def low_priority(cmd: list[str]) -> list[str]:
    """In quiet mode run heavy tools at utility QoS on macOS (efficiency cores,
    yields to everything else), or niced elsewhere."""
    if not QUIET["on"] or cmd[0] not in ("ffmpeg",):
        return cmd
    if platform.system() == "Darwin" and shutil.which("taskpolicy"):
        return ["taskpolicy", "-c", "utility", *cmd]
    if shutil.which("nice"):
        return ["nice", "-n", "10", *cmd]
    return cmd


@functools.lru_cache(maxsize=1)
def hw_encoder() -> str | None:
    """Apple's hardware H.264 encoder if this ffmpeg has it."""
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except OSError:
        return None
    return "h264_videotoolbox" if "h264_videotoolbox" in out else None


def run(cmd: list[str]) -> str:
    r = subprocess.run(low_priority(cmd), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-2000:]}")
    return r.stdout


def probe(path: Path) -> dict:
    out = json.loads(run(["ffprobe", "-v", "error", "-print_format", "json",
                          "-show_format", "-show_streams", str(path)]))
    v = next((s for s in out["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in out["streams"] if s["codec_type"] == "audio"), None)
    info = {"duration": float(out["format"].get("duration", 0) or 0),
            "has_video": v is not None, "has_audio": a is not None}
    if v:
        num, den = (v.get("avg_frame_rate") or "0/1").split("/")
        info.update(width=v.get("width"), height=v.get("height"),
                    fps=round(float(num) / float(den), 3) if float(den) else None,
                    vcodec=v.get("codec_name"))
    if a:
        info.update(sample_rate=int(a.get("sample_rate", 0)), channels=a.get("channels"))
    return info


def media_id(rel: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "-", Path(rel).stem).strip("-").lower()[:40]
    return f"{stem}-{hashlib.sha1(rel.encode()).hexdigest()[:6]}"


def scan(project: Project) -> list[dict]:
    items = []
    for folder, role in (("raw", "raw"), ("broll", "broll")):
        base = project.dir(folder)
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            ext = p.suffix.lower()
            if ext not in VIDEO_EXT | AUDIO_EXT:
                continue
            rel = str(p.relative_to(project.root))
            items.append({"id": media_id(rel), "path": rel, "role": role,
                          "kind": "video" if ext in VIDEO_EXT else "audio"})
    return items


def proxy_cmd(src: Path, dst: Path, height: int, quiet: bool, hw: str | None) -> list[str]:
    """Small H.264 stand-in for editing: keyframe every 12 frames so the browser
    scrubs fast. Uses the Mac's media engine (hardware decode + encode) when
    available, which barely touches the CPU; otherwise a light software encode."""
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if hw and platform.system() == "Darwin":
        cmd += ["-hwaccel", "videotoolbox"]
    cmd += ["-i", str(src), "-vf", f"scale=-2:'min({height},ih)',fps='min(30,source_fps)'"]
    if hw:
        cmd += ["-c:v", hw, "-b:v", "1500k" if quiet else "3000k", "-realtime", "1" if quiet else "0"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "ultrafast" if quiet else "veryfast", "-crf", "28" if quiet else "25"]
        if quiet:
            cmd += ["-threads", "2"]
    cmd += ["-g", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
            "-movflags", "+faststart", str(dst)]
    return cmd


def make_proxy(src: Path, dst: Path, height: int | None = None) -> None:
    quiet = QUIET["on"]
    height = height or (480 if quiet else 720)
    dst.parent.mkdir(parents=True, exist_ok=True)
    hw = hw_encoder()
    try:
        run(proxy_cmd(src, dst, height, quiet, hw))
    except RuntimeError:
        if not hw:
            raise
        run(proxy_cmd(src, dst, height, quiet, None))  # hardware path refused this file


def make_wav(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1",
         "-ar", "16000", "-c:a", "pcm_s16le", str(dst)])


def load_wav(path: Path) -> np.ndarray:
    raw = run_bytes(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le",
                     "-ac", "1", "-ar", "16000", "-"])
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def run_bytes(cmd: list[str]) -> bytes:
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode()[-2000:])
    return r.stdout


def envelope(samples: np.ndarray, sr: int = 16000) -> np.ndarray:
    hop = sr // ENV_RATE
    n = len(samples) // hop
    frames = np.abs(samples[: n * hop]).reshape(n, hop).max(axis=1)
    onset = np.maximum(np.diff(frames, prepend=frames[:1]), 0)  # transients (claps)
    return (onset - onset.mean()) / (onset.std() + 1e-9)


def find_offset(cam: np.ndarray, ext: np.ndarray, max_s: float = 120.0) -> tuple[float, float]:
    """Seconds to shift `ext` so it lines up with `cam` (positive: ext starts
    later in the camera clip), and a confidence score (peak / mean)."""
    a, b = envelope(cam), envelope(ext)
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    corr = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    lags = np.concatenate([np.arange(0, len(a)), np.arange(-len(b) + 1, 0)])
    vals = np.concatenate([corr[: len(a)], corr[n - len(b) + 1:]])
    m = int(max_s * ENV_RATE)
    mask = np.abs(lags) <= m
    lags, vals = lags[mask], vals[mask]
    i = int(np.argmax(vals))
    conf = float(vals[i] / (np.abs(vals).mean() + 1e-9))
    return lags[i] / ENV_RATE, conf


def sync_audio(project: Project, media: list[dict]) -> list[dict]:
    """Pair each external audio file in raw/ with the camera clip it matches
    best; store offset so transcription and the cut use the clean audio."""
    cams = [m for m in media if m["role"] == "raw" and m["kind"] == "video" and m.get("has_audio")]
    exts = [m for m in media if m["role"] == "raw" and m["kind"] == "audio"]
    pairs = []
    for ext in exts:
        ext_s = load_wav(project.root / ext["wav"])
        best = None
        for cam in cams:
            off, conf = find_offset(load_wav(project.root / cam["wav"]), ext_s)
            if best is None or conf > best[2]:
                best = (cam, off, conf)
        if best and best[2] > 8:
            cam, off, conf = best
            cam["synced_audio"] = {"media": ext["id"], "offset": round(off, 3),
                                   "confidence": round(conf, 1)}
            ext["synced_to"] = cam["id"]
            pairs.append({"camera": cam["id"], "audio": ext["id"], "offset": off, "confidence": conf})
    return pairs


def ingest(project: Project, proxies: bool = True, log=print, progress=None) -> list[dict]:
    QUIET["on"] = project.brief.get("performance", "quiet") != "fast"
    project.set_stage("ingest", "running")
    old = {m["id"]: m for m in project.read_json(project.media_index_path, []) or []}
    media = []
    items = scan(project)
    if not items:
        project.set_stage("ingest", "error", error="no video or audio files found")
        raise ValueError("No video or audio files were found in the footage folder.")
    for n, item in enumerate(items):
        if progress:
            progress(n / len(items))
        src = project.root / item["path"]
        prev = old.get(item["id"], {})
        stat = src.stat()
        fresh = prev.get("mtime") == stat.st_mtime and prev.get("size") == stat.st_size
        if fresh:
            media.append(prev)
            continue
        log(f"ingest {item['path']}")
        item.update(probe(src), mtime=stat.st_mtime, size=stat.st_size)
        if item["has_audio"]:
            wav = project.work / "audio" / f"{item['id']}.wav"
            if not (wav.exists() and wav.stat().st_size > 0 and wav.stat().st_mtime >= stat.st_mtime):
                make_wav(src, wav)
            item["wav"] = str(wav.relative_to(project.root))
        if proxies and item["has_video"]:
            px = project.work / "proxies" / f"{item['id']}.mp4"
            if not (px.exists() and px.stat().st_size > 0 and px.stat().st_mtime >= stat.st_mtime):
                make_proxy(src, px)  # reuse stand-ins from an interrupted run
            item["proxy"] = str(px.relative_to(project.root))
        media.append(item)
    pairs = sync_audio(project, media)
    for p in pairs:
        log(f"synced {p['audio']} -> {p['camera']} at {p['offset']:+.3f}s (conf {p['confidence']:.0f})")
    project.write_json(project.media_index_path, media)
    project.set_stage("ingest", "done", count=len(media), synced=len(pairs))
    return media
