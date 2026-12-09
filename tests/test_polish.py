"""Editor's polish: retakes, clean edges, no micro-clips, the transition and
camera-move plan, smooth dialogue, and an export with transitions + finish."""
import pytest

from studio import music, polish, render, styles
from studio.parse import mark_retakes, smooth_pieces, trim_edges

from .test_pipeline import HAVE_FF, dur, footage, project  # noqa: F401
from .test_select import W


def test_false_start_dropped_keep_last_take():
    ws = W("We started in. We started in twenty nineteen with two people.")
    assert mark_retakes(ws) == 1
    kept = " ".join(w["w"] for w in ws if not w.get("filler"))
    assert kept == "We started in twenty nineteen with two people."


def test_lead_in_and_trailing_fragment_trimmed():
    ws = W("So the team grew fast because people loved it. And then we kind of")
    trim_edges(ws)
    kept = " ".join(w["w"] for w in ws if not w.get("filler"))
    assert kept == "the team grew fast because people loved it."


def test_no_micro_clips_but_fillers_stay_cut():
    assert smooth_pieces([[0, 2], [2.1, 4]]) == [[0, 4]]            # tiny pause: play through
    assert smooth_pieces([[0, 2], [2.4, 2.7], [3.0, 5]]) == [[0, 2], [2.4, 5]]  # sliver joins nearest neighbour
    assert smooth_pieces([[0, 2], [2.1, 4]], removed=[(2.0, 2.1)]) == [[0, 2], [2.1, 4]]


def _edl():
    m1, m2 = {"id": "a"}, {"id": "b"}
    rows = [("c1", m1, 0, 5), ("c1", m1, 6, 8), ("c1", m1, 9, 10), ("c2", m1, 40, 44), ("c3", m2, 0, 3)]
    out, rec = [], 0.0
    for c, m, a, b in rows:
        out.append({"clip": c, "media": m, "in": a, "out": b, "rec_in": rec, "rec_out": rec + b - a})
        rec += b - a
    return out


def test_plan_punch_ins_and_transitions():
    edl, rc = _edl(), {"clips": [{"id": "c1"}, {"id": "c2"}, {"id": "c3"}], "questions": []}
    pl = polish.plan(edl, rc, {"transition_style": "smart"})
    assert [p["jump"] for p in pl] == [False, True, True, False, False]
    assert pl[1]["zoom"][0] == polish.PUNCH and pl[2]["zoom"][0] == 1.0  # alternate framings
    assert pl[0]["zoom"][1] > pl[0]["zoom"][0]  # slow push on the 5 s hold
    assert pl[3]["trans"] and pl[3]["trans"][0] == "fade"  # 30 s jump through the take: new beat
    assert pl[4]["trans"] is None  # another camera: a clean cut
    pl = polish.plan(edl, rc, {"transition_style": "whip", "push_in": False, "smooth_jumps": False})
    assert [bool(p["trans"]) for p in pl] == [False, False, False, True, True]
    assert all(p["zoom"] == (1.0, 1.0) for p in pl)
    assert polish.handles(pl, 2) == (0, pl[3]["trans"][1] / 2)


def test_audio_handles_respect_removed_words():
    words = [{"w": "um", "s": 4.9, "e": 5.3}, {"w": "next", "s": 10.1, "e": 10.4}]
    edl = _edl()
    room = polish.word_room(words, 6.0, 8.0)
    assert room[0] == pytest.approx(0.68)
    hin, hout = polish.audio_handles(edl, 1, True, (0.01, 5), (0, 100))
    assert hin == 0.01 and hout == polish.JUMP_X
    hin, hout = polish.audio_handles(edl, 3, True, (5, 5), (0, 100))
    assert (hin, hout) == (polish.J_LEAD, polish.L_TAIL)


@pytest.mark.skipif(not HAVE_FF, reason="needs ffmpeg + espeak-ng")
def test_export_with_transitions_finish_and_end_card(project, tmp_path):
    rc = project.read_json(project.roughcut_path)
    music.save_sound(project, {"transition_style": "dissolve", "finish": "film", "push_in": True})
    edl = render.edit_list(project, rc)
    pl = polish.plan(edl, rc, music.load_sound(project))
    assert any(p["trans"] for p in pl)
    mix = music.build_mix(project, edl, rc, music.load_sound(project), tmp_path / "mix.wav", final=False)
    assert dur(mix) == pytest.approx(edl[-1]["rec_out"], abs=0.1)
    lib = styles.Kits(tmp_path / "lib")
    kit = lib.save({"name": "Test", "end_card": {"seconds": 2, "text": "Thanks"}})
    styles.save_style(project, {"kit": kit["id"], "end_card": True, "logo": False})
    st = styles.project_style(project, lib)
    vid = render.render_final(project, st, {"resolution": "720", "quality": "standard"}, log=lambda *_: None)
    assert dur(vid) == pytest.approx(edl[-1]["rec_out"] + 2, abs=0.25)
