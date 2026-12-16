"""Music and sound effects from Epidemic Sound, matched to the edit.

Talks to Epidemic Sound's MCP server with the user's own API key (made at
epidemicsound.com/account/api-keys, kept in the macOS Keychain, never sent
anywhere but Epidemic Sound). Downloads use their own subscription.

Also: beat detection, snapping cuts to the beat, and the sound plan stored
in work/sound.json (track, volumes, per-clip audio, sound effects)."""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

from .project import Project

ENDPOINT = "https://www.epidemicsound.com/a/mcp-service/mcp"
KEY_LINK = "https://www.epidemicsound.com/account/api-keys"
SERVICE = "obCINE Epidemic Sound"


class MusicError(RuntimeError):
    pass


# key storage ------------------------------------------------------------------

def _key_file() -> Path:
    return Path(os.environ.get("STUDIO_CONFIG", Path.home() / ".config" / "obcine")) / "epidemic_key"


def _use_keychain() -> bool:
    return platform.system() == "Darwin" and not os.environ.get("STUDIO_CONFIG")


def get_key() -> str | None:
    if os.environ.get("STUDIO_EPIDEMIC_KEY"):
        return os.environ["STUDIO_EPIDEMIC_KEY"]
    if _use_keychain():
        r = subprocess.run(["security", "find-generic-password", "-s", SERVICE, "-a", "default", "-w"],
                           capture_output=True, text=True)
        return r.stdout.strip() or None if r.returncode == 0 else None
    f = _key_file()
    return f.read_text().strip() or None if f.exists() else None


def set_key(key: str) -> None:
    key = key.strip()
    if _use_keychain():
        subprocess.run(["security", "add-generic-password", "-U", "-s", SERVICE, "-a", "default", "-w", key],
                       check=True, capture_output=True)
        return
    f = _key_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(key)
    f.chmod(0o600)


def clear_key() -> None:
    if _use_keychain():
        subprocess.run(["security", "delete-generic-password", "-s", SERVICE, "-a", "default"],
                       capture_output=True)
    else:
        _key_file().unlink(missing_ok=True)


# MCP client -------------------------------------------------------------------

class Epidemic:
    """Minimal MCP (streamable HTTP) client for Epidemic Sound's tools."""

    def __init__(self, key: str | None = None, endpoint: str | None = None):
        self.key = key or get_key()
        if not self.key:
            raise MusicError("Epidemic Sound isn't connected yet.")
        self.endpoint = endpoint or os.environ.get("STUDIO_EPIDEMIC_URL") or ENDPOINT
        self.session: str | None = None
        self._id = 0

    def _post(self, payload: dict) -> dict | None:
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"}
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(self.endpoint, data=json.dumps(payload).encode(), headers=headers,
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                sid = r.headers.get("Mcp-Session-Id")
                if sid:
                    self.session = sid
                body = r.read().decode("utf-8", "replace")
                ctype = r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise MusicError("Epidemic Sound didn't accept the API key. Make a new one and paste it again.")
            raise MusicError(f"Epidemic Sound error {e.code}")
        except urllib.error.URLError as e:
            raise MusicError(f"Couldn't reach Epidemic Sound ({e.reason}). Check the internet connection.")
        if "id" not in payload or not body.strip():
            return None
        if "text/event-stream" in ctype:
            msgs = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:") and line[5:].strip()]
            msg = next((m for m in msgs if m.get("id") == payload["id"]), msgs[-1] if msgs else {})
        else:
            msg = json.loads(body)
        if "error" in msg:
            raise MusicError(msg["error"].get("message", "Epidemic Sound error"))
        return msg.get("result")

    def _rpc(self, method: str, params: dict | None = None, notify: bool = False):
        payload = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            self._id += 1
            payload["id"] = self._id
        return self._post(payload)

    def connect(self) -> None:
        if self.session is not None:
            return
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "obCINE", "version": "1"}})
        self.session = self.session or ""
        self._rpc("notifications/initialized", notify=True)

    def call(self, tool: str, args: dict, retries: int = 3) -> dict:
        self.connect()
        for attempt in range(retries):
            res = self._rpc("tools/call", {"name": tool, "arguments": args}) or {}
            text = "".join(c.get("text", "") for c in res.get("content") or [] if c.get("type") == "text")
            data = res.get("structuredContent")
            if data is None:
                try:
                    data = json.loads(text) if text else {}
                except json.JSONDecodeError:
                    data = {"message": text}
            if res.get("isError") or (isinstance(data, dict) and data.get("errors")):
                msg = text or json.dumps(data.get("errors"))
                m = re.search(r"retryAfterSeconds\D+(\d+)", msg)
                if "RETRY_LATER" in msg and attempt < retries - 1:
                    time.sleep(min(20, int(m.group(1)) if m else 5))
                    continue
                if "subscription" in msg.lower():
                    raise MusicError("Downloading needs a paid Epidemic Sound subscription on this account.")
                raise MusicError(msg[:300] or "Epidemic Sound error")
            return data
        raise MusicError("Epidemic Sound is busy; try again in a minute.")


def _find(obj, key):
    """First value for `key` anywhere in a nested result."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def _track(rec: dict) -> dict:
    af = rec.get("audioFile") or {}
    artist = next((c["artist"]["name"] for c in rec.get("credits") or [] if c.get("role") == "MAIN_ARTIST"), "")
    return {"id": rec["id"], "title": rec.get("title", ""), "artist": artist, "bpm": rec.get("bpm"),
            "duration": round((af.get("durationInMilliseconds") or 0) / 1000, 2),
            "preview": af.get("lqmp3Url"), "cover": rec.get("coverArtUrl"),
            "tags": [t["displayName"] for t in rec.get("tags") or []][:8]}


def search_music(client: Epidemic, term: str, n: int = 8, vocals: bool = False) -> list[dict]:
    args = {"query": {"term": term}, "first": n, "filter": {"vocals": vocals}}
    data = client.call("SearchRecordings", args)
    nodes = _find(data, "nodes") or []
    return [_track(x["recording"]) for x in nodes if x.get("recording")]


def search_sfx(client: Epidemic, term: str, n: int = 8, max_ms: int | None = 8000) -> list[dict]:
    args = {"query": {"term": term}, "first": n}
    if max_ms:
        args["filter"] = {"duration": {"max": max_ms}}
    data = client.call("SearchSoundEffects", args)
    out = []
    for x in _find(data, "nodes") or []:
        s = x.get("soundEffect") or {}
        af = s.get("audioFile") or {}
        out.append({"id": s.get("id"), "title": s.get("title", ""), "preview": af.get("lqmp3Url"),
                    "duration": round((af.get("durationInMilliseconds") or 0) / 1000, 2),
                    "tags": [t.get("displayName") for t in s.get("tags") or []][:6]})
    return out


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_track(client: Epidemic, track: dict, dest_dir: Path, target_s: float | None = None) -> dict:
    """Download a track as WAV. When the edit is shorter than the track (and
    under 5 min), ask Epidemic Sound for a version cut to fit with a proper
    ending."""
    tid = track["id"]
    fitted = bool(target_s and 8 < target_s < min(300, (track.get("duration") or 1e9) - 4))
    dest = dest_dir / (f"{tid}-{int(target_s)}s.wav" if fitted else f"{tid}.wav")
    if dest.exists():
        return {**track, "file": dest.name, "fitted": fitted}
    if fitted:
        try:
            job = client.call("EditRecording", {"id": tid, "input": {
                "targetDurationMs": int(target_s * 1000), "downloadAudioFormat": "WAV",
                "maxResults": 1, "skipStems": True}})
            job_id = _find(job, "id")
            edit_id = None
            for _ in range(60):
                st = client.call("PollEditRecordingJob", {"id": job_id})
                status = _find(st, "status")
                if status == "COMPLETED":
                    edits = _find(st, "edits")
                    edit_id = (edits[0]["id"] if edits else None) or (_find(st, "edit") or {}).get("id")
                    break
                if status == "FAILED":
                    break
                time.sleep(2)
            if edit_id:
                dl = client.call("DownloadRecordingEdit", {"input": {"jobId": job_id, "editId": edit_id}})
                _download(_find(dl, "assetUrl"), dest)
                return {**track, "file": dest.name, "fitted": True}
        except MusicError:
            pass  # fall back to the full track
        dest = dest_dir / f"{tid}.wav"
        fitted = False
        if dest.exists():
            return {**track, "file": dest.name, "fitted": False}
    dl = client.call("DownloadRecording", {"id": tid, "options": {"fileType": "WAV", "stemType": "FULL"}})
    _download(_find(dl, "assetUrl"), dest)
    return {**track, "file": dest.name, "fitted": False}


def fetch_sfx(client: Epidemic, sfx: dict, dest_dir: Path) -> dict:
    dest = dest_dir / f"sfx-{sfx['id']}.wav"
    if not dest.exists():
        dl = client.call("DownloadSoundEffect", {"id": sfx["id"], "options": {"fileType": "WAV"}})
        _download(_find(dl, "assetUrl"), dest)
    return {**sfx, "file": dest.name}


# picking music for this edit ----------------------------------------------------

MOOD_WORDS = ["calm", "warm", "hopeful", "uplifting", "inspiring", "emotional", "epic", "dramatic",
              "playful", "energetic", "upbeat", "dark", "mysterious", "peaceful", "confident", "nostalgic",
              "acoustic", "cinematic", "documentary", "corporate", "folk", "ambient", "piano", "guitar",
              "rustic", "modern", "minimal", "bold", "gentle", "authentic", "friendly", "serious"]


def music_query(brief: dict, kit: dict | None = None) -> str:
    """A short search phrase from the creative direction and brand voice."""
    text = " ".join([brief.get("creative_direction") or "", brief.get("audience") or "",
                     ((kit or {}).get("voice") or {}).get("tone") or ""]).lower()
    moods = [w for w in MOOD_WORDS if re.search(rf"\b{w}", text)]
    if not moods:
        moods = ["warm", "inspiring"]
    base = "documentary" if not any(w in moods for w in ("documentary", "corporate", "cinematic")) else ""
    return " ".join(dict.fromkeys(moods[:4] + ([base] if base else []))).strip()


SOUND_HINTS = {"hammer": "hammer hits wood", "saw": "hand saw wood", "chainsaw": "chainsaw",
               "power tool": "power drill", "drill": "drill", "wind": "wind gust", "bird": "birds ambience",
               "water": "water stream", "engine": "engine", "door": "door", "applause": "applause",
               "laughter": "crowd laugh", "footsteps": "footsteps", "rain": "rain", "fire": "fire crackle"}


def sfx_ideas(events: list[dict]) -> list[str]:
    """Search ideas for sound effects, from the sounds heard in the clips."""
    ideas = ["whoosh transition", "soft impact"]
    for e in events:
        for k, q in SOUND_HINTS.items():
            if k in e["label"] and q not in ideas:
                ideas.append(q)
    return ideas[:8]


# beats ---------------------------------------------------------------------------

def load_audio(path: Path, sr: int = 22050) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def beat_times(path: Path, bpm: float | None = None, sr: int = 22050) -> dict:
    """Beat grid of a music file: tempo from the catalogue (or estimated),
    phase from the onset envelope. Returns {"bpm", "beats": [s, ...]}."""
    y = load_audio(path, sr)
    hop = 512
    n = len(y) // hop
    if n < 8:
        return {"bpm": bpm or 0, "beats": []}
    frames = y[: n * hop].reshape(n, hop)
    spec = np.abs(np.fft.rfft(frames * np.hanning(hop), axis=1))
    flux = np.maximum(0, np.diff(np.log1p(spec), axis=0)).sum(axis=1)
    flux = np.concatenate([[0], flux])
    flux = (flux - flux.mean()) / (flux.std() + 1e-9)
    fps = sr / hop
    if not bpm:
        ac = np.correlate(flux, flux, "full")[len(flux) - 1:]
        lags = np.arange(len(ac))
        lo, hi = int(fps * 60 / 180), int(fps * 60 / 60)
        lag = lo + int(np.argmax(ac[lo:hi] * np.exp(-0.5 * ((np.log2(60 * fps / lags[lo:hi]) - np.log2(110)) / 0.9) ** 2)))
        bpm = 60 * fps / lag
        # the lag is a whole number of frames (about ±2 % at 120 BPM): refine the
        # tempo over the whole song so the grid doesn't drift off the music
        sm = np.convolve(flux, np.hanning(5) / np.hanning(5).sum(), "same")
        frames_x = np.arange(n)
        best_b, best_s = bpm, -1e9
        for b in np.arange(bpm * 0.96, bpm * 1.04, 0.05):
            per = 60 / b * fps
            for ph in np.linspace(0, per, 24, endpoint=False):
                sc = np.interp(np.arange(ph, n - 1, per), frames_x, sm).mean()
                if sc > best_s:
                    best_s, best_b = sc, b
        bpm = best_b
    period = 60 / bpm * fps
    best, phase = -1e9, 0.0
    for ph in np.linspace(0, period, 48, endpoint=False):
        idx = np.round(np.arange(ph, n, period)).astype(int)
        idx = idx[idx < n]
        sc = flux[idx].mean() if len(idx) else -1e9
        if sc > best:
            best, phase = sc, ph
    beats = np.arange(phase, n, period) / fps
    return {"bpm": round(float(bpm), 2), "beats": [round(float(b), 3) for b in beats]}


def snap_to_beats(rc: dict, media: dict, beats: list[float], music_offset: float = 0.0,
                  max_shift: float | None = None, every: int = 1) -> int:
    """Nudge each cut onto the nearest music beat by lengthening or
    shortening the end of the piece before it, never clipping a word or
    repeating footage. Returns how many cuts moved."""
    if len(beats) < 2:
        return 0
    period = float(np.median(np.diff(beats)))
    grid = np.array(beats[::max(1, every)]) - music_offset
    if max_shift is None:  # up to one grid step, nearest first: every cut can find a beat it fits
        max_shift = period * max(1, every) * 1.01
    moved = 0
    rec = 0.0
    enabled = [c for c in rc["clips"] if c.get("enabled")]
    seq = [(c, j) for c in enabled for j in range(len(c["pieces"])) if c["pieces"][j][1] - c["pieces"][j][0] > 0.04]
    for k, (c, j) in enumerate(seq):
        a, b = c["pieces"][j]
        cut = rec + (b - a)
        if k == len(seq) - 1:
            break
        i = int(np.argmin(np.abs(grid - cut)))
        options = sorted([g for g in grid[max(0, i - 2): i + 3] if abs(g - cut) <= max_shift],
                         key=lambda g: abs(g - cut))
        words = c.get("words") or []
        last_end = max((w["e"] for w in words if a <= (w["s"] + w["e"]) / 2 <= b), default=a)
        next_start = min((w["s"] for w in words if w["s"] >= b - 0.02), default=float("inf"))
        nxt = c["pieces"][j + 1][0] if j + 1 < len(c["pieces"]) else float("inf")
        dur = (media.get(c["media"]) or {}).get("duration") or float("inf")
        for g in options:
            nb = b + (g - cut)
            if nb <= last_end + 0.04 or nb >= next_start - 0.03 or nb > nxt - 0.02 or nb > dur or nb - a < 0.3:
                continue
            c["pieces"][j][1] = round(nb, 3)
            b = nb
            moved += 1
            break
        rec += b - a
    return moved


# sound plan ---------------------------------------------------------------------

DEFAULT_SOUND = {
    "track": None,          # chosen music: {id, title, artist, bpm, file, fitted, duration, preview}
    "music": True,          # include music in previews and exports
    "music_db": -14.0,      # music level under no speech
    "duck_db": -10.0,       # extra reduction while someone is talking
    "music_offset": 0.0,    # where in the track the music clip starts (its in-point, s)
    "music_start": 0.0,     # where on the edit's timeline the music clip starts (s)
    "music_len": None,      # how long the music clip runs on the timeline (None: to the end of the edit)
    "music_fade_in": 0.0,
    "music_fade_out": 2.5,
    "beats": [],
    "clip_audio": {},       # clip id -> "original" | "voice" | "mute"
    "default_audio": "auto",  # auto: speech kept (voice only if there's music under it), b-roll muted
    "sfx": [],              # [{id, title, file, at (timeline s), db}]
    "voiceovers": [],       # [{id, file (work/voiceover), at (timeline s), dur, db}] recorded in the studio
    "fit": "cut_to_music",  # cut_to_music: the song plays whole and cuts land on its beat; fit_music: song edited to the cut
    "snap_every": 1,        # cut on every beat (1), every 2 beats or every bar (4)
    "transitions": "auto",  # auto | cut | dissolve | dip | flash | whip | zoom | blur | slide (see edit.TRANSITIONS)
    "transition_s": None,   # length of each transition (None: the editing style's own)
    "motion": "auto",       # camera motion: auto | off | subtle | dynamic (punch-ins on jump cuts, slow push-ins)
    "edit_style": "auto",   # auto (from the brief) | calm | balanced | dynamic
    "highlights": [],       # lines unmuted from the transcript: [{id, media, s, e, text}] (source time)
    "shot_beats": 0,        # beat edit: 0 follows the music (energy and sections); or 1, 2, 4, 8 beats a shot
    "beat_fx": True,        # beat edit: flash/punch at song lifts, fade up at drops, zoom pulses on downbeats
    "smooth_audio": True,   # J and L cuts at clip changes (crossfades at every cut are always on)
    "finish": "clean",      # finishing look: clean | film | vignette | glow (edit.FINISHES)
    "whoosh": False,        # a soft whoosh at each new question
    "whoosh_file": None,
    "mix": {},              # channel strips: voice / music / sfx / master (see MIX_DEFAULT)
    "suggestions": [],      # last music search results
    "query": "",
}


EQ_FLAT = {"lowcut": False, "low": 0.0, "mid": 0.0, "mid_f": 2500, "high": 0.0, "comp": 0, "denoise": False}
MIX_DEFAULT = {
    "voice": {"db": 0.0, "mute": False, "preset": "flat", "eq": dict(EQ_FLAT)},
    "music": {"db": 0.0, "mute": False, "preset": "flat", "eq": dict(EQ_FLAT)},
    "sfx": {"db": 0.0, "mute": False},
    "master": {"db": 0.0, "loudness": "-14", "limiter": True},
}
EQ_PRESETS = {
    "voice": {
        "flat": ("Flat", {}),
        "clarity": ("Voice clarity", {"lowcut": True, "low": -2, "mid": 3, "mid_f": 3000, "high": 2, "comp": 40}),
        "warm": ("Warm & close", {"lowcut": True, "low": 3, "mid": -1, "mid_f": 800, "high": -1, "comp": 35}),
        "podcast": ("Broadcast", {"lowcut": True, "low": 2, "mid": 2, "mid_f": 2500, "high": 3, "comp": 65}),
        "outdoor": ("Outdoor / wind", {"lowcut": True, "low": -6, "mid": 2, "mid_f": 2800, "high": 0, "comp": 40, "denoise": True}),
        "noisy": ("Noisy room", {"lowcut": True, "low": -3, "mid": 2, "mid_f": 2200, "high": -2, "comp": 30, "denoise": True}),
        "phone": ("Telephone", {"lowcut": True, "low": -12, "mid": 6, "mid_f": 1500, "high": -12, "comp": 50}),
    },
    "music": {
        "flat": ("Flat", {}),
        "under_voice": ("Make room for voices", {"low": 0, "mid": -4, "mid_f": 2500, "high": -1}),
        "punchy": ("Punchy", {"low": 4, "mid": -1, "mid_f": 500, "high": 2, "comp": 40}),
        "warm": ("Warm", {"low": 2, "mid": 0, "high": -3}),
        "bright": ("Bright & airy", {"low": -2, "mid": 0, "high": 4}),
        "lofi": ("Lo-fi", {"lowcut": True, "low": -4, "mid": 2, "mid_f": 1200, "high": -8}),
    },
}


def mix_settings(sound: dict) -> dict:
    m = {k: {**v, **({"eq": dict(v["eq"])} if "eq" in v else {})} for k, v in MIX_DEFAULT.items()}
    for k, v in (sound.get("mix") or {}).items():
        if k in m:
            m[k].update({kk: vv for kk, vv in v.items() if kk != "eq"})
            if "eq" in v and "eq" in m[k]:
                m[k]["eq"].update(v["eq"])
    return m


def eq_chain(eq: dict) -> list[str]:
    f = []
    if eq.get("lowcut"):
        f.append("highpass=f=80:poles=2")
    if eq.get("denoise"):
        f.append("afftdn=nr=12:nf=-40")
    if abs(eq.get("low", 0)) > 0.05:
        f.append(f"bass=g={eq['low']:.1f}:f=120:w=0.7")
    if abs(eq.get("mid", 0)) > 0.05:
        f.append(f"equalizer=f={int(eq.get('mid_f', 2500))}:t=q:w=1.0:g={eq['mid']:.1f}")
    if abs(eq.get("high", 0)) > 0.05:
        f.append(f"treble=g={eq['high']:.1f}:f=7000:w=0.7")
    c = float(eq.get("comp", 0) or 0)
    if c > 0:  # 0..100 -> gentle to firm levelling
        f.append(f"acompressor=threshold={0.25 - 0.2 * c / 100:.3f}:ratio={1.5 + 4.5 * c / 100:.2f}:"
                 f"attack=10:release=180:makeup={1 + 1.5 * c / 100:.2f}")
    return f


def sound_path(project: Project) -> Path:
    return project.work / "sound.json"


def load_sound(project: Project) -> dict:
    s = dict(DEFAULT_SOUND)
    saved = project.read_json(sound_path(project), {}) or {}
    if saved and "beat_fx" not in saved and saved.get("shot_beats") == 4:
        saved["shot_beats"] = 0  # saved before smart pacing: 4 was only the old default
    s.update(saved)
    return s


def save_sound(project: Project, data: dict) -> dict:
    s = load_sound(project)
    for k in DEFAULT_SOUND:
        if k in data:
            s[k] = data[k]
    if "highlights" in data:
        from .beatcut import clean_highlights
        s["highlights"] = clean_highlights(data["highlights"])
    project.write_json(sound_path(project), s)
    return s


def music_dir(project: Project) -> Path:
    return project.work / "music"


def clip_mode(sound: dict, clip: dict, music_ratio: float | None, voice_ok: bool) -> str:
    """How a clip's own audio is used under the new music."""
    mode = (sound.get("clip_audio") or {}).get(clip["id"])
    if mode not in ("original", "voice", "mute") and clip.get("kind") == "jam":
        return "original"  # a jam's own sound is the music
    if mode not in ("original", "voice", "mute"):
        mode = sound.get("default_audio")
    if mode in ("original", "voice", "mute"):
        return mode if (mode != "voice" or voice_ok) else "original"
    speaks = any(not w.get("filler") for w in clip.get("words") or [])
    if not sound.get("track") or not sound.get("music", True):
        return "original"
    if not speaks:
        return "mute"
    return "voice" if (voice_ok and (music_ratio or 0) > 0.25) else "original"


# mixing --------------------------------------------------------------------------

def voice_available() -> bool:
    from . import analyze
    return bool(analyze.capabilities().get("isolate"))


def plan_audio(project: Project, edl: list[dict], rc: dict, sound: dict, voice_ok: bool | None = None) -> list[dict]:
    """Per piece of the cut: which audio plays ('original', 'voice', 'mute')."""
    from . import analyze
    if voice_ok is None:
        voice_ok = voice_available() if sound.get("track") else False
    clips = {c["id"]: c for c in rc["clips"]}
    ratios: dict[str, float | None] = {}
    out = []
    for p in edl:
        mid = p["media"]["id"]
        if mid not in ratios:
            ratios[mid] = (project.read_json(analyze.sounds_path(project, mid)) or {}).get("music_ratio")
        out.append({**p, "mode": clip_mode(sound, clips[p["clip"]], ratios[mid], voice_ok)})
    return out


def question_starts(edl: list[dict], rc: dict) -> list[float]:
    clips = {c["id"]: c for c in rc["clips"]}
    out, last = [], None
    for p in edl:
        q = clips[p["clip"]].get("question")
        if q and q != last and p["rec_in"] > 0.5:
            out.append(p["rec_in"])
        last = q or last
    return out


def music_span(sound: dict, total: float, track_dur: float | None = None) -> tuple[float, float, float]:
    """(timeline start, in-point in the song, length) of the music clip."""
    start = max(0.0, float(sound.get("music_start") or 0))
    off = max(0.0, float(sound.get("music_offset") or 0))
    ln = sound.get("music_len")
    ln = max(0.0, total - start) if ln in (None, "") else max(0.0, float(ln))
    if track_dur:
        ln = min(ln, max(0.0, track_dur - off))
    return start, off, min(ln, max(0.0, total - start))


def beat_offset(sound: dict) -> float:
    """Song time minus timeline time: what snapping subtracts from the beat grid."""
    return float(sound.get("music_offset") or 0) - float(sound.get("music_start") or 0)


XFADE = 0.03  # seconds of overlap each side of a cut in the dialogue


def _read_pcm(path: Path) -> np.ndarray:
    import wave
    with wave.open(str(path), "rb") as f:
        x = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        return x.reshape(-1, f.getnchannels())


def _wav_np(path: Path) -> tuple[np.ndarray, int]:
    import wave
    with wave.open(str(path), "rb") as f:
        sr = f.getframerate()
    x = _read_pcm(path)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return x[:, :2], sr


def assemble_dialogue(plan: list[dict], parts: list, out: Path, sr: int, total: float) -> Path:
    """Lay each piece's audio on the timeline, crossfading every cut: equal
    power between different moments, equal gain where the source simply
    continues (so there is no bump)."""
    import wave
    n = int(round(total * sr)) + 1
    buf = np.zeros((n, 2), np.float32)
    for i, (p, (path, pre, src, post)) in enumerate(zip(plan, parts)):
        if src is None or (not isinstance(path, np.ndarray) and not Path(path).exists()):
            continue
        x = path if isinstance(path, np.ndarray) else _read_pcm(path)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        at = int(round((p["rec_in"] - pre) * sr))
        prev_ok = i > 0 and parts[i - 1][2] is not None
        next_ok = i + 1 < len(plan) and parts[i + 1][2] is not None
        contin_in = prev_ok and plan[i - 1]["media"]["id"] == p["media"]["id"] and abs(plan[i - 1]["out"] - p["in"]) < 0.01
        contin_out = next_ok and plan[i + 1]["media"]["id"] == p["media"]["id"] and abs(plan[i + 1]["in"] - p["out"]) < 0.01
        g = np.ones(len(x), np.float32)
        h_in, h_out, short = int(round(pre * sr)), int(round(post * sr)), int(0.006 * sr)
        x_in, x_out = min(h_in, int(round(XFADE * sr))), min(h_out, int(round(XFADE * sr)))

        def ramp(k, contin):
            r = np.linspace(0, 1, max(1, k), dtype=np.float32)
            return r if contin else np.sin(r * np.pi / 2)
        if prev_ok and h_in:
            k = min(h_in + x_in, len(x) // 2)  # J-cut: most of a long lead sits before the cut
            g[:k] = ramp(k, contin_in)
        else:  # nothing before: silent handle, then a short fade in
            g[:h_in] = 0
            g[h_in:h_in + short] = ramp(short, False)[:len(g[h_in:h_in + short])]
        if next_ok:
            k = min(h_out + x_out, len(x) // 2)  # L-cut: a long tail fades out after the cut
            g[len(x) - k:] *= ramp(k, contin_out)[::-1]
        else:
            g[max(0, len(x) - h_out):] = 0
            e = max(0, len(x) - h_out)
            g[max(0, e - short):e] *= ramp(short, False)[::-1][-(e - max(0, e - short)):] if e else 1
        x = x * g[:, None]
        a, b = max(0, at), min(n, at + len(x))
        if b > a:
            buf[a:b] += x[a - at:b - at]
    pcm = (np.clip(buf, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(out), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())
    return out


def build_mix(project: Project, edl: list[dict], rc: dict, sound: dict, out: Path, tail: float = 0.0,
              final: bool = True, log=print) -> Path:
    """The edit's whole soundtrack as one WAV: dialogue (original, voice-only
    or muted per clip), music ducked under speech, and sound effects."""
    import tempfile
    from . import analyze
    from .ingest import low_priority
    media_all = {m["id"]: m for m in project.read_json(project.media_index_path, [])}
    sr = 48000 if final else 24000
    plan = plan_audio(project, edl, rc, sound)
    total = edl[-1]["rec_out"] if edl else 0.0
    # highlights: lines picked in the transcript play even where the clip is muted
    from .beatcut import clean_highlights, highlight_spans
    hls = clean_highlights(sound.get("highlights"))
    if hls:
        ex = []
        for p in plan:
            if p["mode"] != "mute":
                ex.append(p)
                continue
            for a, b in highlight_spans(hls, p["media"]["id"], p["in"], p["out"]):
                ex.append({**p, "in": a, "out": b, "rec_in": p["rec_in"] + a - p["in"],
                           "rec_out": p["rec_in"] + b - p["in"], "mode": "original", "clip": p["clip"] + "#hl"})
        plan = ex
    xf = XFADE
    wav_cache: dict = {}
    from . import edit
    smooth = sound.get("smooth_audio", True) is not False
    words_by_media: dict = {}
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        parts = []
        for i, p in enumerate(plan):
            m, dur = p["media"], p["out"] - p["in"]
            part = tdp / f"a{i:05d}.wav"
            src, start = None, p["in"]
            if p["mode"] == "voice":
                try:
                    vp, off = analyze.isolate_voice(project, m, media_all)
                    src, start = vp, p["in"] - off
                except Exception as e:  # noqa: BLE001
                    log(f"voice isolation unavailable for {m['path']}: {e}")
                    p["mode"] = "original"
            if p["mode"] == "original":
                sync = m.get("synced_audio")
                if sync and sync["media"] in media_all:
                    em = media_all[sync["media"]]
                    src = project.root / (em["path"] if final else (em.get("wav") or em["path"]))
                    start = p["in"] - sync["offset"]
                elif m.get("has_audio", True):
                    src = project.root / (m["path"] if final or not m.get("wav") else m["wav"])
            # a few ms of handle either side, so neighbouring pieces crossfade
            # instead of butting together (no clicks, no gaps, no "chop")
            pre, post = min(xf, max(0.0, start)), xf
            if src is None:
                parts.append((part, 0.0, None, 0.0))
                continue
            # J and L cuts where the clip changes: the next line's sound leads in a
            # touch early and the room sound of the last one runs on under the new
            # shot, never reaching into a word the edit removed
            if smooth:
                if m["id"] not in words_by_media:
                    words_by_media[m["id"]] = (project.read_json(project.transcript_path(m["id"])) or {}).get("words") or []
                room = edit.word_room(words_by_media[m["id"]], p["in"], p["out"])
                if i and plan[i - 1]["clip"] != p["clip"]:
                    pre = max(pre, min(edit.J_LEAD, room[0], max(0.0, start)))
                if i + 1 < len(plan) and plan[i + 1]["clip"] != p["clip"]:
                    post = max(post, min(edit.L_TAIL, room[1]))
            span = dur + pre + post
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, start - pre):.3f}", "-t", f"{span:.3f}",
                   "-i", str(src), "-vn", "-af", f"aresample={sr},apad=whole_dur={span:.3f}",
                   "-ac", "2", "-ar", str(sr), "-t", f"{span:.3f}", "-c:a", "pcm_s16le", str(part)]
            if not final and str(src).endswith(".wav"):
                # preview: slice the small proxy WAV in memory instead of one ffmpeg per piece
                if src not in wav_cache:
                    wav_cache[src] = _wav_np(src)
                y, wsr = wav_cache[src]
                i0, i1 = int(max(0.0, start - pre) * wsr), int((max(0.0, start - pre) + span) * wsr)
                seg = y[i0:i1]
                n_out = int(round(span * sr))
                if len(seg) < 2:
                    seg = np.zeros((n_out, 2), np.float32)
                else:
                    xs = np.linspace(0, len(seg) - 1, min(n_out, int(round(len(seg) * sr / wsr))))
                    seg = np.stack([np.interp(xs, np.arange(len(seg)), seg[:, c]) for c in range(2)], 1).astype(np.float32)
                    if len(seg) < n_out:
                        seg = np.vstack([seg, np.zeros((n_out - len(seg), 2), np.float32)])
                parts.append((seg, pre, src, post))
                continue
            r = subprocess.run(low_priority(cmd), capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(r.stderr[-1500:])
            parts.append((part, pre, src, post))
        dlg = tdp / "dialogue.wav"
        assemble_dialogue(plan, parts, dlg, sr, total)
        length = total + tail
        if sound.get("voiceovers"):
            from .capture import mix_voiceovers
            dlg = mix_voiceovers(project, sound["voiceovers"], dlg, length, sr, tdp / "dialogue_vo.wav")
        mx = mix_settings(sound)
        vo, mu_, fx_, ma = mx["voice"], mx["music"], mx["sfx"], mx["master"]
        inputs = ["-i", str(dlg)]
        vchain = ",".join([*eq_chain(vo["eq"]), f"volume={-120 if vo['mute'] else vo['db']}dB"])
        if rc.get("jam") and total > 3:  # a part of a jam: in clean, out with a short fade
            from .jam import FADE_IN, FADE_OUT
            vchain += f",afade=t=in:d={FADE_IN},afade=t=out:st={max(0.0, total - FADE_OUT):.3f}:d={FADE_OUT}"
        fc = [f"[0:a]{vchain},apad=whole_dur={length:.3f}[d]"]
        mixes = ["[d]"]
        track = sound.get("track")
        mfile = music_dir(project) / track["file"] if track and track.get("file") else None
        if sound.get("music", True) and not mu_["mute"] and mfile and mfile.exists():
            inputs += ["-i", str(mfile)]
            tdur = (track or {}).get("duration")
            start, off, ln = music_span(sound, length, float(tdur) if tdur else None)
            fi = min(float(sound.get("music_fade_in") or 0), ln / 2)
            fo = min(float(sound.get("music_fade_out") if sound.get("music_fade_out") is not None else 2.5), ln / 2)
            ms = int(start * 1000)
            fc.append(f"[1:a]atrim=start={off:.3f}:duration={max(0.01, ln):.3f},asetpts=PTS-STARTPTS,aresample={sr},"
                      + (f"afade=t=in:d={fi:.3f}," if fi > 0 else "")
                      + (f"afade=t=out:st={max(0, ln - fo):.3f}:d={fo:.3f}," if fo > 0 else "")
                      + (f"adelay={ms}:all=1,aresample={sr}:async=1:first_pts=0," if ms else "")
                      + f"apad=whole_dur={length:.3f},atrim=end={length:.3f},"
                      + "".join(x + "," for x in eq_chain(mu_["eq"]))
                      + f"volume={float(sound.get('music_db', -14)) + mu_['db']}dB[m]")
            # duck the music while people talk (dialogue drives a compressor on the music)
            duck = abs(float(sound.get("duck_db", -10)))
            ratio = max(1.5, min(20, 10 ** (duck / 20) * 2))
            fc.append("[d]asplit=2[d1][ds]")
            mixes = ["[d1]"]
            fc.append(f"[m][ds]sidechaincompress=threshold=0.02:ratio={ratio:.1f}:attack=80:release=600:makeup=1[md]")
            mixes.append("[md]")
        n_in = len(inputs) // 2
        effects = [dict(x) for x in sound.get("sfx") or []]
        if sound.get("whoosh") and sound.get("whoosh_file"):
            for t in question_starts(edl, rc):
                effects.append({"file": sound["whoosh_file"], "at": max(0.0, t - 0.35), "db": -12})
        for fx in effects:
            f = music_dir(project) / fx["file"]
            if not f.exists() or fx_["mute"]:
                continue
            inputs += ["-i", str(f)]
            ms = int(float(fx.get("at", 0)) * 1000)
            fc.append(f"[{n_in}:a]aresample={sr},volume={float(fx.get('db', -8)) + fx_['db']}dB,adelay={ms}|{ms},"
                      f"apad=whole_dur={length:.3f}[x{n_in}]")
            mixes.append(f"[x{n_in}]")
            n_in += 1
        master = [f"volume={ma['db']}dB"]
        if final and ma.get("loudness") not in (None, "off", ""):
            master.append(f"loudnorm=I={float(ma['loudness']):.0f}:TP=-1.5:LRA=11")
        if ma.get("limiter", True):
            master.append("alimiter=limit=0.95")
        fc.append(f"{''.join(mixes)}amix=inputs={len(mixes)}:normalize=0:duration=first,"
                  f"{','.join(master)},aresample={sr},atrim=end={length:.3f}[out]")
        cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(fc), "-map", "[out]",
               "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", str(out)]
        r = subprocess.run(low_priority(cmd), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-1500:])
    return out
