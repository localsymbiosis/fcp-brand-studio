"""Music map: what an editor hears in a song before cutting to it.

From the audio of the chosen track this finds the beat grid, which beat is
the "one" of each bar (downbeats), how loud and busy each beat is (energy),
where the song changes section (verse, chorus, drop, breakdown) and the
accents worth hitting with a cut or a pulse. The beat edit uses it to pace
the cut the way a person would: long shots in quiet parts, quick cuts when
the song lifts, every section change on a cut.

Pure numpy, cached per track in work/music_map.json.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 22050
MAP_VERSION = 2   # 2: adds quiet beats (pauses); older cached maps are rebuilt
QUIET_DB = 12.0   # a beat this many dB under the music around it is a pause
HOP = 512
NFFT = 2048


def _spec(y: np.ndarray) -> np.ndarray:
    n = 1 + (len(y) - NFFT) // HOP
    if n < 8:
        return np.zeros((0, NFFT // 2 + 1), np.float32)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(y[idx] * np.hanning(NFFT).astype(np.float32), axis=1)).astype(np.float32)


def _norm01(x: np.ndarray, lo: float = 5, hi: float = 95) -> np.ndarray:
    if not len(x):
        return x
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    return np.clip((x - a) / (b - a + 1e-9), 0, 1)


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < 2:
        return x
    w = np.hanning(k + 2)[1:-1]
    w /= w.sum()
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), w, "valid")


def analyse(y: np.ndarray, beats: list[float], sr: int = SR) -> dict:
    """Downbeats, per-beat energy, sections and accents for a beat grid."""
    beats = [b for b in beats if b * sr < len(y)]
    if len(beats) < 8:
        return {"beats": beats, "downbeat_phase": 0, "energy": [0.5] * len(beats), "sections": [],
                "accents": [], "quiet": [], "bar": 4}
    S = _spec(y)
    fps = sr / HOP
    freqs = np.fft.rfftfreq(NFFT, 1 / sr)
    logS = np.log1p(S)
    flux_all = np.concatenate([[0], np.maximum(0, np.diff(logS, axis=0)).sum(1)])
    low = freqs < 150
    flux_low = np.concatenate([[0], np.maximum(0, np.diff(logS[:, low], axis=0)).sum(1)])
    rms = np.sqrt((S ** 2).mean(1))
    # 12-bin chroma for harmony changes
    band = (freqs > 60) & (freqs < 4000)
    pc = (np.round(12 * np.log2(freqs[band] / 440.0)) % 12).astype(int)
    chroma = np.zeros((len(S), 12), np.float32)
    for k in range(12):
        chroma[:, k] = S[:, band][:, pc == k].sum(1)
    chroma /= chroma.sum(1, keepdims=True) + 1e-9
    cent = (S * freqs).sum(1) / (S.sum(1) + 1e-9)

    # per-beat features
    fr = [int(b * fps) for b in beats] + [len(S)]
    def agg(x, f=np.mean):
        return np.array([f(x[a:max(a + 1, b)]) if a < len(x) else 0.0 for a, b in zip(fr, fr[1:])])
    e_rms = agg(rms)
    e_flux = agg(flux_all)
    e_low = np.array([flux_low[max(0, a - 2):a + 3].max() if a < len(flux_low) else 0 for a in fr[:-1]])
    hit = np.array([flux_all[max(0, a - 2):a + 3].max() if a < len(flux_all) else 0 for a in fr[:-1]])
    b_chroma = np.array([chroma[a:max(a + 1, b)].mean(0) if a < len(chroma) else np.zeros(12)
                         for a, b in zip(fr, fr[1:])])
    b_cent = agg(cent)
    nb = len(beats)

    # downbeats: the phase (of 4) where kicks land and the harmony changes
    hchange = np.concatenate([[0], np.abs(np.diff(b_chroma, axis=0)).sum(1)])
    sc = []
    for ph in range(4):
        sel = np.arange(ph, nb, 4)
        sc.append(_norm01(e_low)[sel].mean() + 0.7 * _norm01(hchange)[sel].mean())
    phase = int(np.argmax(sc))

    # energy: loudness + busyness, normalised over the song, smoothed over a bar
    loud = 20 * np.log10(e_rms + 1e-6)
    energy = 0.6 * _norm01(loud) + 0.4 * _norm01(e_flux)
    energy = _smooth(energy, 4)

    # sections: novelty between the 4 bars before and after each downbeat
    feat = np.column_stack([_norm01(loud), _norm01(e_flux), _norm01(b_cent), b_chroma * 3])
    W = 16
    nov = np.zeros(nb)
    for i in range(phase, nb, 4):
        a, b = feat[max(0, i - W):i], feat[i:i + W]
        if len(a) >= 8 and len(b) >= 8:
            nov[i] = np.linalg.norm(a.mean(0) - b.mean(0))
    cand = [i for i in range(phase, nb, 4) if nov[i] > 0]
    sections = [0]
    if cand:
        thr = np.percentile(nov[cand], 70)
        ranked = sorted(cand, key=lambda i: -nov[i])
        picked: list[int] = []
        for i in ranked:
            if nov[i] < thr:
                break
            if all(abs(i - j) >= 16 for j in picked) and 16 <= i <= nb - 8:
                picked.append(i)
        # prefer phrase starts (every 8 bars from the first downbeat) when close
        fixed = []
        for i in picked:
            ph = phase + round((i - phase) / 32) * 32
            fixed.append(ph if abs(ph - i) <= 4 and 0 < ph < nb else i)
        sections += sorted(set(fixed))
    secs = []
    for k, s in enumerate(sections):
        e = sections[k + 1] if k + 1 < len(sections) else nb
        if e - s < 1:
            continue
        en = float(energy[s:e].mean())
        if secs and abs(en - secs[-1]["energy"]) < 0.06:  # same level: one section
            secs[-1]["j"] = int(e)
            secs[-1]["energy"] = round(float(energy[secs[-1]["i"]:e].mean()), 3)
            continue
        secs.append({"i": int(s), "j": int(e), "t": round(beats[s], 3), "energy": round(en, 3)})
    # name the sections by their level against the rest of the song
    if secs:
        top = max(s["energy"] for s in secs)
        for k, s in enumerate(secs):
            s["level"] = "high" if s["energy"] >= 0.75 * top and s["energy"] > 0.45 else \
                "low" if s["energy"] <= 0.4 * top or s["energy"] < 0.3 else "mid"
            prev = secs[k - 1]["energy"] if k else s["energy"]
            s["lift"] = round(s["energy"] - prev, 3)  # > 0.15: a drop/chorus hits here

    # pauses: beats far quieter than the music around them (a break, a stop,
    # a held breath). The beat edit holds a shot through these instead of
    # landing a cut or a quick fill on the silence.
    quiet = []
    for i in range(nb):
        near = loud[max(0, i - 8):i + 9]
        if loud[i] < float(np.median(near)) - QUIET_DB:
            quiet.append(i)
    # accents: beats that hit much harder than the music around them
    hz = (hit - _smooth(hit, 16)) / (hit.std() + 1e-9)
    accents = [int(i) for i in np.where(hz > 1.8)[0]]
    return {"beats": [round(float(b), 3) for b in beats], "downbeat_phase": phase,
            "energy": [round(float(x), 3) for x in energy], "sections": secs, "accents": accents, "quiet": quiet,
            "bar": 4, "bpm": round(60 / float(np.median(np.diff(beats))), 1)}


def for_sound(project, sound: dict) -> dict | None:
    """The map of the sound's chosen track (cached by file and beat grid)."""
    from . import music as mu
    track = sound.get("track") or {}
    beats = sound.get("beats") or []
    if not track.get("file") or not beats:
        return None
    path = mu.music_dir(project) / track["file"]
    cache = project.work / "music_map.json"
    got = project.read_json(cache)
    key = f"v{MAP_VERSION}:{track['file']}:{len(beats)}:{beats[0]:.3f}:{beats[-1]:.3f}"
    if got and got.get("key") == key:
        return got
    if not Path(path).exists():
        return None
    y = mu.load_audio(Path(path), SR)
    m = analyse(y, beats, SR)
    m["key"] = key
    project.write_json(cache, m)
    return m


def describe(m: dict | None) -> str:
    if not m or not m.get("sections"):
        return ""
    lv = [s["level"] for s in m["sections"]]
    return f"{m.get('bpm', 0):.0f} BPM · {len(lv)} sections (" + " → ".join(lv) + ")"
