"""Music-led pacing: song map, section-aware shot lengths, beat effects, beat titles."""
import numpy as np

from studio import beatcut, edit, motion, musicmap

SR = 22050


def song(sections, bpm=120, pickup=1):
    """Synthetic song: quiet parts (hats + soft pad) and loud parts (kick, snare, loud pad)."""
    P = 60 / bpm
    bars = sum(b for _, b in sections)
    N = int((bars * 4 + pickup) * P * SR) + SR
    y = np.zeros(N, np.float32)
    rng = np.random.default_rng(1)
    tt = np.arange(int(0.3 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 12)
    snare = rng.normal(0, 1, len(tt)) * np.exp(-tt * 25) * 0.5
    hat = rng.normal(0, 1, int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / SR * 80) * 0.15

    def add(t, sig):
        i = int(t * SR)
        j = min(N, i + len(sig))
        y[i:j] += sig[: j - i]
    beat = pickup
    for name, n in sections:
        for b in range(n):
            f = (220, 174.6, 196, 261.6)[b % 4]
            for k in range(4):
                t = beat * P
                add(t, hat)
                if name == "loud":
                    add(t, kick if k in (0, 2) else snare)
                if k == 0:
                    d = np.arange(int(4 * P * SR)) / SR
                    add(t, (0.2 if name == "loud" else 0.08) * np.sin(2 * np.pi * f * d))
                beat += 1
    y /= np.abs(y).max() * 1.1
    beats = [round(pickup * P + i * P, 3) for i in range(bars * 4)]
    return y, beats


def test_song_map_finds_downbeats_and_sections():
    y, beats = song([("soft", 16), ("loud", 16), ("soft", 8), ("loud", 8)])
    m = musicmap.analyse(y, beats)
    assert m["downbeat_phase"] == 0
    starts = [s["i"] for s in m["sections"]]
    assert starts == [0, 64, 128, 160]
    assert [s["level"] for s in m["sections"]] == ["low", "high", "low", "high"]


def grid_song(y, beats):
    m = musicmap.analyse(y, beats)
    snd = {"beats": beats, "music_offset": 0, "music_start": 0}
    grid = beatcut.timeline_grid(snd, beats[-1])
    return beatcut.Song(grid, snd, m)


def test_pacing_follows_the_music():
    y, beats = song([("soft", 16), ("loud", 16)])
    sg = grid_song(y, beats)
    end = len(sg.grid) - 1
    shots = beatcut.fill(sg, 0, end, 0, "balanced")
    lens = {}
    for a, b in shots:
        lv = sg.section(a)["level"]
        lens.setdefault(lv, []).append(b - a)
        if b - a >= 4 and a > 1:
            assert sg.downbeat(a)  # long shots start on the one
    assert np.median(lens["low"]) >= 2 * np.median(lens["high"])
    # every section change is a cut
    cut_at = {a for a, _ in shots}
    assert any(sg.section_start(i) for i in cut_at)
    # the bar before the lift is cut faster than the rest of the quiet part
    lift = next(i for i in range(len(sg.grid)) if sg.section_start(i))
    before = [b - a for a, b in shots if lift - 4 <= a < lift]
    assert max(before) < np.median(lens["low"])
    fx = beatcut.beat_fx(sg, [("beat", None, a, b) for a, b in shots], "auto", True, "balanced")
    at_lift = fx[[a for a, _ in shots].index(lift)]
    assert at_lift.get("cut") == "flash"


def test_zoom_and_cut_effects_build_valid_filters():
    pre, post = edit.zoom_filters(1.0, 0.05, 4.0, 1280, 720, pulses=[1.0, 3.0], cut="punch", drift=-1)
    assert "eval=frame" in post[0] and "gte(t,1.000)" in post[0] and "(1-min(t/4.000,1))" in post[0]
    assert "sin(t*55)" in post[1]
    _, post = edit.zoom_filters(1.0, 0.0, 1.0, 1280, 720, cut="flash")
    assert post == ["fade=t=in:st=0:d=0.24:color=white"]


def test_beat_title_lands_words_on_beats():
    grid = [i * 0.5 for i in range(40)]
    t = motion.fit_to_beats(motion.clean({"text": "built by hand", "at": 2.2, "dur": 2, "preset": "beat"}), grid)
    assert t["at"] == 2.0 and t["beats"] == [0.0, 0.5, 1.0]
    ev = motion.ass_events([t], {"colors": {"text": "#ffffff", "accent": "#ff8800", "secondary": "#000000"},
                                 "fonts": {}}, 1280, 720)
    assert any("\\t(500,501,\\alpha&H00&)" in e for e in ev)


def test_shots_hold_through_a_pause_in_the_song():
    # a loud part with a two-beat stop in the middle (the 0:50 fill in Timber Framing)
    y, beats = song([("soft", 8), ("loud", 16)])
    P = beats[1] - beats[0]
    stop = 8 * 4 + 22  # beats 54 and 55: well inside the loud part, off the phrase start
    a, b = int(beats[stop] * SR), int((beats[stop] + 2 * P) * SR)
    y[a:b] = 0
    sg = grid_song(y, beats)
    m = sg.mm
    assert {stop, stop + 1} <= set(m["quiet"])
    assert not [q for q in m["quiet"] if q < stop - 1]  # the soft intro is not a pause
    shots = beatcut.fill(sg, 0, len(sg.grid) - 1, 0, "balanced")
    quiet_grid = [i for i in range(len(sg.grid)) if sg.pause(i)]
    assert quiet_grid
    starts = [s for s, _ in shots]
    assert not [i for i in quiet_grid if i in starts]  # no cut lands on the silence
    held = [(s, e) for s, e in shots if s < quiet_grid[0] < e]
    assert held and held[0][1] > quiet_grid[-1]  # one shot runs over it
    assert shots == sorted(shots) and all(e == s2 for (_, e), (s2, _) in zip(shots, shots[1:]))
    fx = beatcut.beat_fx(sg, [("beat", None, s, e) for s, e in shots], "auto", True, "balanced")
    hs, _ = held[0]
    for p in fx[starts.index(hs)].get("pulses", []):
        k = next(i for i in range(len(sg.grid)) if abs(sg.grid[i] - sg.grid[hs] - p) < 1e-3)
        assert not sg.pause(k)
