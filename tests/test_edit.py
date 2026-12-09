import shutil
import subprocess
import wave

import numpy as np
import pytest

from studio import edit
from studio.parse import select_best
from studio.project import Project


def W(text, t0=0.0, gap=0.05, wd=0.3):
    out, t = [], t0
    for w in text.split():
        out.append({"w": w, "s": round(t, 3), "e": round(t + wd, 3), "p": 0.9})
        t += wd + gap
    return out


def cut(ws):
    return [w["w"] for w in ws if w.get("filler")]


def test_false_start_lead_in_and_tail():
    ws = W("So we went to the we went to the shop and bought tools. you know")
    edit.mark_edit_words(ws)
    assert cut(ws) == ["So", "we", "went", "to", "the", "you", "know"]
    kept = " ".join(w["w"] for w in ws if not w.get("filler"))
    assert kept == "we went to the shop and bought tools."


def test_short_clip_keeps_its_words():
    ws = W("Yeah definitely.")
    edit.mark_edit_words(ws)
    assert not cut(ws)


def test_refine_bridges_stubs_and_pointless_cuts():
    assert edit.refine_pieces([[0, 2], [2.05, 4]]) == [[0, 4]]
    assert edit.refine_pieces([[0, 2], [2.2, 2.4], [3.5, 5]]) == [[0, 2.4], [3.5, 5]]
    assert edit.refine_pieces([[0, 2], [3, 5]]) == [[0, 2], [3, 5]]


def test_completeness_prefers_finished_thoughts():
    assert edit.completeness(W("It saves us two hours a day.")) > edit.completeness(W("and it saves us two hours"))


def test_retakes_keep_the_better_take():
    a = {"id": "a", "kind": "answer", "question_id": "Q1", "words": W("We picked it because the support team answered in minutes."), "objectives": []}
    b = {"id": "b", "kind": "answer", "question_id": "Q1", "words": W("um we picked it because uh the support team answered in minutes"), "objectives": []}
    b["words"][0]["filler"] = "hard"
    b["words"][4]["filler"] = "hard"
    c = {"id": "c", "kind": "answer", "question_id": "Q1", "words": W("Pricing was the other big reason for our whole team honestly."), "objectives": []}
    for x in (a, b, c):
        x["pieces"] = [[x["words"][0]["s"], x["words"][-1]["e"]]]
    select_best([a, b, c], target_s=None, by_question=True)
    assert a["enabled"] and not b["enabled"] and b["retake_of"] == "a"


def _wav(path, segments, sr=16000, dur=4.0):
    x = np.zeros(int(sr * dur), np.float32)
    for s, e in segments:
        t = np.arange(int(s * sr), int(e * sr))
        x[t] = 0.3 * np.sin(2 * np.pi * 220 * t / sr)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((x * 32767).astype(np.int16).tobytes())


def test_snap_moves_cut_into_silence(tmp_path):
    # speech really runs 1.0-1.62 (Whisper said 1.0-1.5) and 2.2-3.0
    _wav(tmp_path / "a.wav", [(1.0, 1.62), (2.2, 3.0)])
    en = edit.Energy(tmp_path / "a.wav")
    words = [{"w": "hello", "s": 1.0, "e": 1.5}, {"w": "there", "s": 2.2, "e": 3.0}]
    out = edit.snap_to_quiet([[0.95, 1.55], [2.15, 3.05]], words, en)
    assert out[0][1] >= 1.62  # end no longer clips the real tail of the word
    assert out[1][0] <= 2.2


def test_style_from_brief_and_plan():
    assert edit.auto_style({"creative_direction": "Warm, documentary, calm pacing"}) == "calm"
    assert edit.auto_style({"creative_direction": "punchy energetic reels"}) == "dynamic"
    look = edit.resolve({"transitions": "auto", "motion": "auto"}, {"creative_direction": "calm"})
    assert look["xfade"] == "fade" and look["punch"] > 1
    m1, m2 = {"id": "m1"}, {"id": "m2"}
    edl = [{"clip": "c1", "media": m1, "in": 0, "out": 3, "rec_in": 0, "rec_out": 3},
           {"clip": "c1", "media": m1, "in": 4, "out": 6, "rec_in": 3, "rec_out": 5},
           {"clip": "c2", "media": m2, "in": 0, "out": 3, "rec_in": 5, "rec_out": 8}]
    clips = {"c1": {"kind": "answer", "question_id": "Q1"}, "c2": {"kind": "answer", "question_id": "Q1"}}
    pl = edit.plan(edl, clips, look)
    assert [x["kind"] for x in pl] == ["start", "jump", "camera"]
    assert pl[1]["zoom"] > 1 and pl[2]["zoom"] == 1.0  # punch on the jump cut, reset on the new camera
    assert pl[2]["trans"] == "fade" and pl[1]["trans"] is None
    off = edit.resolve({"transitions": "cut", "motion": "off"})
    assert all(x["trans"] is None and x["zoom"] == 1.0 for x in edit.plan(edl, clips, off))


HAVE_FF = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


@pytest.mark.skipif(not HAVE_FF, reason="needs ffmpeg")
def test_render_with_motion_transitions_and_crossfaded_dialogue(tmp_path):
    from studio import render
    p = Project.init(tmp_path / "proj")
    raw = p.root / "raw"
    raw.mkdir(exist_ok=True)
    for name, src in (("a", "testsrc2"), ("b", "smptebars")):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"{src}=s=640x360:r=30:d=8",
                        "-f", "lavfi", "-i", "sine=f=330:d=8", "-shortest", "-c:v", "libx264", "-c:a", "aac",
                        str(raw / f"{name}.mp4")], check=True)
    media = [{"id": n, "path": f"raw/{n}.mp4", "role": "raw", "kind": "video", "duration": 8, "width": 640,
              "height": 360, "fps": 30, "has_audio": True} for n in ("a", "b")]
    p.write_json(p.media_index_path, media)
    wds = W("one two three four five six seven eight.")
    clips = [{"id": "c1", "media": "a", "kind": "answer", "question_id": "Q1", "enabled": True,
              "words": wds, "pieces": [[0.5, 2.5], [3.0, 5.0]], "start": 0, "end": 5},
             {"id": "c2", "media": "b", "kind": "answer", "question_id": "Q2", "enabled": True,
              "words": wds, "pieces": [[1.0, 4.0]], "start": 0, "end": 5}]
    p.write_json(p.roughcut_path, {"clips": clips, "questions": [], "approved": True})
    p.write_json(p.work / "sound.json", {"transitions": "dissolve", "motion": "dynamic"})
    style = {"captions": False, "titles": False, "logo": False, "end_card": False, "grade_used": "natural",
             "kit_data": None}
    out = render.render_final(p, style, {"resolution": "720", "captions": False}, log=lambda *_: None)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(out)], capture_output=True, text=True).stdout)
    assert abs(dur - 7.0) < 0.15  # transitions don't change the length of the edit
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                              str(out)], capture_output=True, text=True).stdout.split()
    assert "audio" in streams and "video" in streams


def test_refine_keeps_deliberate_cuts():
    words = [{"w": "I", "s": 1.0, "e": 1.09, "filler": "repeat"}]
    assert edit.refine_pieces([[0, 0.98], [1.1, 3]], words) == [[0, 0.98], [1.1, 3]]


def test_whole_line_retake_keeps_the_later_take():
    ws = W("We started in. We started in twenty nineteen with two people.")
    assert edit.mark_retakes(ws) == 1
    assert " ".join(w["w"] for w in ws if not w.get("filler")) == "We started in twenty nineteen with two people."


def test_trailing_fragment_trimmed_and_hook():
    ws = W("The team grew fast because people loved it. And then we kind of")
    edit.trim_fragment(ws)
    assert cut(ws) == ["And", "then", "we", "kind", "of"]
    assert edit.hook(W("You never need three tools")) == 1.0 and edit.hook(W("the team grew")) == 0.0


def test_word_room_keeps_handles_off_removed_words():
    words = [{"w": "um", "s": 4.9, "e": 5.3}, {"w": "next", "s": 10.1, "e": 10.4}]
    before, after = edit.word_room(words, 6.0, 8.0)
    assert before == pytest.approx(0.68) and after == pytest.approx(2.08)


def test_big_jump_through_a_take_is_a_new_section():
    a = {"id": "a"}
    edl = [{"clip": "c1", "media": a, "in": 0, "out": 5, "rec_in": 0, "rec_out": 5},
           {"clip": "c2", "media": a, "in": 40, "out": 45, "rec_in": 5, "rec_out": 10}]
    clips = {"c1": {"kind": "unmatched"}, "c2": {"kind": "unmatched"}}
    pl = edit.plan(edl, clips, edit.resolve({"transitions": "dissolve"}))
    assert pl[1]["kind"] == "section" and pl[1]["trans"] == "fade"


def test_jl_cuts_finish_and_length(tmp_path):
    from studio import music, render
    p = Project.init(tmp_path / "proj")
    raw = p.root / "raw"
    raw.mkdir(exist_ok=True)
    for name, src in (("a", "testsrc2"), ("b", "smptebars")):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"{src}=s=640x360:r=30:d=8",
                        "-f", "lavfi", "-i", "sine=f=330:d=8", "-shortest", "-c:v", "libx264", "-c:a", "aac",
                        str(raw / f"{name}.mp4")], check=True)
    media = [{"id": n, "path": f"raw/{n}.mp4", "role": "raw", "kind": "video", "duration": 8, "width": 640,
              "height": 360, "fps": 30, "has_audio": True} for n in ("a", "b")]
    p.write_json(p.media_index_path, media)
    wds = W("one two three four five six seven eight.")
    clips = [{"id": "c1", "media": "a", "kind": "answer", "question_id": "Q1", "enabled": True,
              "words": wds, "pieces": [[0.5, 2.5], [3.0, 5.0]], "start": 0, "end": 5},
             {"id": "c2", "media": "b", "kind": "answer", "question_id": "Q2", "enabled": True,
              "words": wds, "pieces": [[1.0, 4.0]], "start": 0, "end": 5}]
    rc = {"clips": clips, "questions": [], "approved": True}
    p.write_json(p.roughcut_path, rc)
    p.write_json(p.work / "sound.json", {"transitions": "dip", "finish": "film", "smooth_audio": True})
    edl = render.edit_list(p, rc)
    mix = music.build_mix(p, edl, rc, music.load_sound(p), tmp_path / "mix.wav", final=False)
    with wave.open(str(mix)) as w:
        assert abs(w.getnframes() / w.getframerate() - 7.0) < 0.05
    style = {"captions": False, "titles": False, "logo": False, "end_card": False, "grade_used": "natural",
             "kit_data": None}
    out = render.render_final(p, style, {"resolution": "720", "captions": False}, log=lambda *_: None)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(out)], capture_output=True, text=True).stdout)
    assert abs(dur - 7.0) < 0.15
