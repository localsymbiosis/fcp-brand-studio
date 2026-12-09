"""Stage 2a: transcription with word timings (faster-whisper; mlx-whisper on
Apple Silicon when installed and requested)."""
from __future__ import annotations

import re
from pathlib import Path

from .project import Project

# Whisper silently drops disfluencies unless primed to keep them.
FILLER_PROMPT = "Umm, so, uh, let me think, like, hmm. Okay, well, uh, here's what I, um, think."


# Whisper invents words over music and silence. Only decode where a voice
# activity detector hears speech, then drop segments it still isn't sure of.
def speech_regions(wav: Path, pad: float = 0.6, merge_gap: float = 0.8,
                   max_chunk: float = 28.0) -> list[tuple[float, float]] | None:
    """Speech regions in seconds (silero VAD bundled with faster-whisper; no
    download). None when the detector isn't available."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError:
        return None
    from .ingest import load_wav
    audio = load_wav(wav)
    dur = len(audio) / 16000
    opts = VadOptions(threshold=0.35, min_speech_duration_ms=250, min_silence_duration_ms=400,
                      speech_pad_ms=0)
    ts = get_speech_timestamps(audio, opts)
    regions: list[list[float]] = []
    for t in ts:
        s, e = max(0.0, t["start"] / 16000 - pad), min(dur, t["end"] / 16000 + pad)
        if regions and s - regions[-1][1] < merge_gap and e - regions[-1][0] <= max_chunk:
            regions[-1][1] = e
        else:
            regions.append([s, e])
    return [(round(a, 3), round(b, 3)) for a, b in regions]


def merge_regions(a: list, b: list, gap: float = 0.8) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted([*a, *b]):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in out]


def detect_speech(wav: Path) -> list[tuple[float, float]] | None:
    """Speech regions. Music beds hide voices from the detector, so when Apple
    voice isolation is available also listen to an isolated copy (only for
    finding speech; transcribing the isolated audio is less accurate)."""
    import subprocess
    import tempfile
    regions = speech_regions(wav)
    if regions is None:
        return None
    try:
        from . import analyze
        if not analyze.capabilities().get("isolate"):
            return regions
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "in.wav", Path(td) / "voice.wav"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-ac", "1", "-ar", "48000", str(src)],
                           check=True, capture_output=True)
            analyze.run_helper("isolate", str(src), str(out))
            return merge_regions(regions, speech_regions(out) or [])
    except Exception:  # noqa: BLE001 - isolation is a bonus
        return regions


HALLUCINATIONS = re.compile(
    r"^\W*(thank you( (so much|very much))?( for watching)?|thanks for watching|you|bye|"
    r"(please )?(like and )?subscribe.*|we'?ll see you (next time|soon)|see you next time|"
    r"subtitles by.*|transcribed by.*|amara\.org.*|music|\[music\]|\(music\)|♪+)\W*$", re.I)


def _prompt(vocab: str = "") -> str:
    """Keep disfluencies, and teach Whisper the project's own words (title,
    questions, brand) so it spells them right. Whisper reads ~200 tokens."""
    words = " ".join(vocab.split())[:600]
    return (FILLER_PROMPT + (" " + words if words else "")).strip()


def drop_unheard(tr: dict, sounds: dict | None, offset: float = 0.0) -> None:
    """Whisper's favourite inventions ("Thank you.", "Thanks for watching")
    over music: drop them when Apple's sound classifier heard no voice there,
    and drop slow, sparse segments with no voice under them."""
    if not sounds or "speech" not in sounds:
        return
    sp = sounds["speech"]

    def heard(s, e):
        return any(a < e + 0.3 and b > s - 0.3 for a, b in sp)
    bad = []
    for seg in tr["segments"]:
        s, e = seg["s"] + offset, seg["e"] + offset
        n = len(seg["text"].split())
        if heard(s, e):
            continue
        if HALLUCINATIONS.match(seg["text"].strip()) or (e - s > 2 and n / (e - s) < 1.2):
            bad.append((seg["s"], seg["e"]))
    if not bad:
        return
    tr["segments"] = [x for x in tr["segments"] if (x["s"], x["e"]) not in bad]
    tr["words"] = [w for w in tr["words"] if not any(a - 0.05 <= w["s"] and w["e"] <= b + 0.05 for a, b in bad)]


def keep_segment(seg: dict) -> bool:
    if HALLUCINATIONS.match(seg.get("text", "").strip()) and seg.get("no_speech_prob", 0) > 0.2:
        return False
    if seg.get("no_speech_prob", 0) > 0.6 and seg.get("avg_logprob", 0) < -0.8:
        return False
    if seg.get("compression_ratio", 0) > 2.6:  # looping text, a classic hallucination
        return False
    if seg.get("avg_logprob", 0) < -1.4:
        return False
    return True


def _collect(segs, words_of) -> tuple[list, list]:
    words, segments = [], []
    for s in segs:
        if not keep_segment(s):
            continue
        segments.append({"s": round(s["start"], 3), "e": round(s["end"], 3), "text": s["text"].strip()})
        for w in words_of(s):
            if w["e"] - w["s"] > 3.0 and w["p"] < 0.3:  # stretched over music: not a real word
                continue
            words.append(w)
    return words, segments


def _faster_whisper(wav: Path, model: str, language: str | None, progress=None,
                    regions=None, vocab: str = "") -> dict:
    from faster_whisper import WhisperModel

    import os
    threads = 2 if os.environ.get("STUDIO_QUIET", "1") == "1" else 0
    wm = WhisperModel(model, device="auto", compute_type="int8", cpu_threads=threads)
    if regions == []:
        return {"language": language, "words": [], "segments": []}
    clip = [x for r in regions for x in r] if regions else "0"
    segs, info = wm.transcribe(str(wav), language=language, word_timestamps=True,
                               initial_prompt=_prompt(vocab), vad_filter=False,
                               condition_on_previous_text=False, clip_timestamps=clip,
                               hallucination_silence_threshold=2.0)
    raw = []
    for s in segs:
        if progress and info.duration:
            progress(min(1.0, s.end / info.duration))
        raw.append({"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob,
                    "no_speech_prob": s.no_speech_prob, "compression_ratio": s.compression_ratio,
                    "words": [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3),
                               "p": round(w.probability, 3)} for w in (s.words or [])]})
    words, segments = _collect(raw, lambda s: s["words"])
    return {"language": info.language, "words": words, "segments": segments}


def _mlx_whisper(wav: Path, model: str, language: str | None, progress=None,
                 regions=None, vocab: str = "") -> dict:
    import mlx_whisper  # type: ignore

    repo = model if "/" in model else MLX_REPOS.get(model, f"mlx-community/whisper-{model}-mlx")
    if regions == []:
        return {"language": language, "words": [], "segments": []}
    clip = [x for r in regions for x in r] if regions else "0"
    out = mlx_whisper.transcribe(str(wav), path_or_hf_repo=repo, word_timestamps=True,
                                 language=language, initial_prompt=_prompt(vocab),
                                 condition_on_previous_text=False, clip_timestamps=clip,
                                 hallucination_silence_threshold=2.0)

    def words_of(s):
        return [{"w": w["word"].strip(), "s": round(w["start"], 3), "e": round(w["end"], 3),
                 "p": round(w.get("probability", 1.0), 3)} for w in s.get("words", [])]
    words, segments = _collect(out["segments"], words_of)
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
            return "mlx", "turbo"  # small made too many mistakes; turbo runs on the GPU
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
    b = project.brief
    language = language or b.get("language") or "en"
    qs = [q if isinstance(q, str) else q.get("text", "") for q in b.get("survey_questions") or []]
    vocab = " ".join([b.get("title") or "", b.get("vocabulary") or "", *qs])
    by_id = {m["id"]: m for m in media}
    todo = [m for m in media if m["role"] == "raw" and m.get("wav")
            and not (m["kind"] == "audio" and m.get("synced_to"))]
    total = sum(m.get("duration") or 1 for m in todo) or 1
    done_s = 0.0

    def run(wav, m):
        if engine:
            return engine(wav)
        cb = (lambda f: progress((done_s + f * (m.get("duration") or 1)) / total)) if progress else None
        regions = detect_speech(wav)
        if regions == []:
            return {"language": language, "words": [], "segments": [], "no_speech": True}
        # the models don't report progress over clipped regions: estimate it
        import threading
        import time as _t
        stop = threading.Event()
        span = sum(b - a for a, b in regions) if regions else (m.get("duration") or 60)
        expected = 8 + span * 0.25
        t0 = _t.time()

        def ticker():
            while not stop.wait(1.0):
                if cb:
                    try:
                        cb(min(0.95, (_t.time() - t0) / expected))
                    except Exception:  # noqa: BLE001
                        return
        threading.Thread(target=ticker, daemon=True).start()
        try:
            return BACKENDS[backend](wav, model, language, None, regions=regions, vocab=vocab)
        finally:
            stop.set()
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
        drop_unheard(tr, project.read_json(project.work / "sounds" / f"{m['id']}.json"), offset=0.0)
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
