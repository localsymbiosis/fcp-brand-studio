"""Shot looks: what each moment of the footage looks like, for picking shots.

One pass over each proxy at 4 frames a second, 96x54, gives per frame:
sharpness (out-of-focus and smeared frames score low), motion (how much the
picture changes), brightness and a 3x3 colour layout. The beat edit uses it
to skip soft, dark and faded frames, to put the moving shots on the loud
parts of the song and the still ones on the quiet parts, and to keep two
look-alike shots from sitting side by side.
"""
from __future__ import annotations

import subprocess

import numpy as np

FPS = 4
W, H = 96, 54


def _features(frames: np.ndarray) -> dict:
    f = frames.astype(np.float32) / 255.0
    g = f @ np.array([0.299, 0.587, 0.114], np.float32)
    lap = np.abs(4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:])
    sharp = lap.mean((1, 2)) / (g.std((1, 2)) + 0.03)
    motion = np.concatenate([[0], np.abs(np.diff(g, axis=0)).mean((1, 2))])
    luma = g.mean((1, 2))
    flat = g.std((1, 2))
    cells = f.reshape(len(f), 3, H // 3, 3, W // 3, 3).mean((2, 4)).reshape(len(f), 27)
    return {"sharp": sharp, "motion": motion, "luma": luma, "flat": flat, "color": cells}


def analyse_file(path: str) -> dict:
    from .ingest import low_priority
    cmd = low_priority(["ffmpeg", "-v", "error", "-i", path, "-an", "-vf",
                        f"fps={FPS},scale={W}:{H}:flags=area,format=rgb24", "-f", "rawvideo", "-"])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    out = {k: [] for k in ("sharp", "motion", "luma", "flat", "color")}
    last = None
    while True:
        buf = p.stdout.read(size * 240)
        if not buf:
            break
        n = len(buf) // size
        fr = np.frombuffer(buf[: n * size], np.uint8).reshape(n, H, W, 3)
        if last is not None:
            fr2 = np.concatenate([last[None], fr])
            ft = _features(fr2)
            ft = {k: v[1:] for k, v in ft.items()}
        else:
            ft = _features(fr)
        last = fr[-1]
        for k in out:
            out[k].append(ft[k])
    if p.wait() != 0 or not out["sharp"]:  # don't cache a failure as "no frames"
        raise RuntimeError("ffmpeg could not read the frames")
    res = {k: np.concatenate(v) for k, v in out.items()}
    return {"fps": FPS, "n": int(len(res["sharp"])),
            **{k: [round(float(x), 4) for x in res[k]] for k in ("sharp", "motion", "luma", "flat")},
            "color": [[round(float(x), 3) for x in row] for row in res["color"][:: FPS]]}  # 1 per second


class Looks:
    """Per-frame scores of every video in a project, normalised project-wide."""

    def __init__(self, project, media: list[dict], log=print):
        self.d = {}
        for m in media:
            if m.get("kind", "video") != "video":
                continue
            cache = project.work / "shots" / f"{m['id']}.look.json"
            got = project.read_json(cache)
            if not got or got.get("path") != m["path"]:
                src = project.root / (m.get("proxy") or m["path"])
                try:
                    got = analyse_file(str(src))
                except Exception as e:  # noqa: BLE001
                    log(f"shot looks failed for {m['path']}: {e}")
                    continue
                got["path"] = m["path"]
                cache.parent.mkdir(parents=True, exist_ok=True)
                project.write_json(cache, got)
            if got.get("n"):
                self.d[m["id"]] = got
        sh = np.concatenate([np.array(v["sharp"]) for v in self.d.values()]) if self.d else np.zeros(1)
        mo = np.concatenate([np.array(v["motion"]) for v in self.d.values()]) if self.d else np.zeros(1)
        self.s_lo, self.s_hi = np.percentile(sh, 10), np.percentile(sh, 90)
        self.m_lo, self.m_hi = np.percentile(mo, 10), np.percentile(mo, 90)
        self.arr = {}
        for mid, v in self.d.items():
            s = np.clip((np.array(v["sharp"]) - self.s_lo) / (self.s_hi - self.s_lo + 1e-9), 0, 1)
            mo_ = np.clip((np.array(v["motion"]) - self.m_lo) / (self.m_hi - self.m_lo + 1e-9), 0, 1)
            luma, flat = np.array(v["luma"]), np.array(v["flat"])
            bad = (luma < 0.07) | (luma > 0.96) | (flat < 0.035)   # black, blown out or a flat card
            q = s - 1.5 * bad
            self.arr[mid] = {"q": np.concatenate([[0], np.cumsum(q)]),
                             "m": np.concatenate([[0], np.cumsum(mo_)]),
                             "bad": np.concatenate([[0], np.cumsum(bad.astype(float))]),
                             "n": len(q), "color": np.array(v["color"]) if v.get("color") else None}

    def has(self, mid: str) -> bool:
        return mid in self.arr

    def window(self, mid: str, a: float, b: float) -> tuple[float, float, float]:
        """(quality 0..1 (<0 if unusable frames), motion 0..1, share of bad frames) of [a, b]."""
        x = self.arr.get(mid)
        if not x:
            return 0.5, 0.5, 0.0
        i, j = int(a * FPS), max(int(a * FPS) + 1, int(b * FPS))
        i, j = min(i, x["n"] - 1), min(j, x["n"])
        if j <= i:
            return 0.5, 0.5, 0.0
        k = j - i
        return ((x["q"][j] - x["q"][i]) / k, (x["m"][j] - x["m"][i]) / k, (x["bad"][j] - x["bad"][i]) / k)

    def color(self, mid: str, t: float):
        x = self.arr.get(mid)
        if not x or x["color"] is None or not len(x["color"]):
            return None
        return x["color"][min(len(x["color"]) - 1, int(t))]

    def best_window(self, mid: str, a: float, b: float, L: float, want_motion: float | None = None,
                    avoid: list[tuple[float, float]] = ()) -> tuple[float, float] | None:
        """The best L-second window inside [a, b] not overlapping `avoid`:
        sharp, no bad frames, motion near `want_motion`."""
        if b - a < L:
            return None
        best, arg = -1e9, None
        steps = max(1, int((b - a - L) / 0.25))
        for k in range(steps + 1):
            s = a + (b - a - L) * k / steps if steps else a
            e = s + L
            if any(not (e <= x or s >= y) for x, y in avoid):
                continue
            q, m, bad = self.window(mid, s, e)
            sc = q - 3 * bad - (abs(m - want_motion) * 0.6 if want_motion is not None else 0)
            sc -= 0.15 * abs((s + e) / 2 - (a + b) / 2) / max(1.0, b - a)  # a slight pull to the middle
            if sc > best:
                best, arg = sc, (s, e)
        return arg
