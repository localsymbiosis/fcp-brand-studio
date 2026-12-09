"""Stage 2a: transcription with word timings (faster-whisper; mlx-whisper on
Apple Silicon when installed and requested)."""
from __future__ import annotations

from pathlib import Path

from .project import Project

# Whisper silently drops disfluencies unless primed to keep them.
FILLER_PROMPT = "Umm, so, uh, let me think, like, hmm. Okay, well, uh, here's what I, um, think."


def _faster_whisper(wav: Path, model: str, language: str | None, progress=None) -> dict:
    from faster_whisper import WhisperModel

    import os
    threads = 2 if os.environ.get("STUDIO_QUIET", "1") == "1" else 0
    wm = WhisperModel(model, device="auto", compute_type="int8", cpu_threads=threads)
    segs, info = wm.transcribe(str(wav), language=language, word_timestamps=True,
                               initial_prompt=FILLER_PROMPT, vad_filter=False,
                               condition_on_previous_text=False)
    words, segments = [], []
    for s in segs:
        if progress and info.duration:
            progress(min(1.0, s.end / info.duration))
        segments.append({"s": round(s.start, 3), "e": round(s.end, 3), "text": s.text.strip()})
        for w in s.words or []:
            words.append({"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3),
                          "p": round(w.probability, 3)})
    return {"language": info.language, "words": words, "segments": segments}


def _mlx_whisper(wav: Path, model: str, language: str | None, progress=None) -> dict:
    import mlx_whisper  # type: ignore

    repo = model if "/" in model else MLX_REPOS.get(model, f"mlx-community/whisper-{model}-mlx")
    out = mlx_whisper.transcribe(str(wav), path_or_hf_repo=repo, word_timestamps=True,
                                 language=language, initial_prompt=FILLER_PROMPT,
                                 condition_on_previous_text=False)
    words, segments = [], []
    for s in out["segments"]:
        segments.append({"s": round(s["start"], 3), "e": round(s["end"], 3), "text": s["text"].strip()})
        for w in s.get("words", []):
            words.append({"w": w["word"].strip(), "s": round(w["start"], 3), "e": round(w["end"], 3),
                          "p": round(w.get("probability", 1.0), 3)})
    return {"language": out.get("language"), "words": words, "segments": segments}


MLX_REPOS = {"turbo": "mlx-community/whisper-large-v3-turbo",
             "large-v3": "mlx-community/whisper-large-v3-mlx"}
BACKENDS = {"faster-whisper": _faster_whisper, "mlx": _mlx_whisper}


def best_backend(quiet: bool = True) -> tuple[str, str]:
    """Apple Silicon: mlx on the GPU, the small model in quiet mode (about a
    third of the work of large-v3-turbo) or turbo for best quality. Elsewhere
    faster-whisper on CPU."""
    import platform
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx_whisper  # noqa: F401
            return "mlx", "small" if quiet else "turbo"
        except ImportError:
            pass
    return "faster-whisper", "base" if quiet else "small"


def transcribe(project: Project, model: str = "small", backend: str = "faster-whisper",
               language: str | None = None, force: bool = False, log=print,
               engine=None, progress=None) -> dict[str, dict]:
    """Transcribe every raw clip. A camera clip with synced external audio is
    transcribed from the clean audio and its timings shifted into camera time.
    `engine(wav_path) -> {"words": [...], "segments": [...]}` overrides the
    backend (used by tests)."""
    media = project.read_json(project.media_index_path, []) or []
    by_id = {m["id"]: m for m in media}
    todo = [m for m in media if m["role"] == "raw" and m.get("wav")
            and not (m["kind"] == "audio" and m.get("synced_to"))]
    total = sum(m.get("duration") or 1 for m in todo) or 1
    done_s = 0.0

    def run(wav, m):
        if engine:
            return engine(wav)
        cb = (lambda f: progress((done_s + f * (m.get("duration") or 1)) / total)) if progress else None
        return BACKENDS[backend](wav, model, language, cb)
    project.set_stage("transcribe", "running")
    results = {}
    for m in media:
        if m["role"] != "raw":
            continue
        if m["kind"] == "audio" and m.get("synced_to"):
            continue  # transcribed via its camera clip
        if not m.get("wav"):
            continue
        out_path = project.transcript_path(m["id"])
        if out_path.exists() and not force:
            results[m["id"]] = project.read_json(out_path)
            done_s += m.get("duration") or 1
            continue
        src_wav, offset = m["wav"], 0.0
        sync = m.get("synced_audio")
        if sync and sync["media"] in by_id:
            src_wav, offset = by_id[sync["media"]]["wav"], sync["offset"]
        log(f"transcribe {m['path']}" + (f" (clean audio, {offset:+.3f}s)" if offset else ""))
        tr = run(project.root / src_wav, m)
        if offset:
            for w in tr["words"]:
                w["s"], w["e"] = round(w["s"] + offset, 3), round(w["e"] + offset, 3)
            for s in tr["segments"]:
                s["s"], s["e"] = round(s["s"] + offset, 3), round(s["e"] + offset, 3)
        tr.update(media=m["id"], source_audio=src_wav, offset=offset)
        project.write_json(out_path, tr)
        results[m["id"]] = tr
        done_s += m.get("duration") or 1
        if progress:
            progress(done_s / total)
    project.set_stage("transcribe", "done", count=len(results))
    return results
