from studio.parse import build_pieces, chunk_span, find_questions, select_best


def W(text, t0=0.0, gap=0.05, wd=0.3, filler=()):
    out, t = [], t0
    for w in text.split():
        out.append({"w": w, "s": round(t, 3), "e": round(t + wd, 3), "p": 0.9})
        if w.lower().strip(",.") in filler:
            out[-1]["filler"] = "hard"
        t += wd + gap
    return out


def clip(kind, qid, words, objectives=()):
    return {"kind": kind, "question_id": qid, "words": words, "objectives": list(objectives),
            "pieces": build_pieces(words, words[0]["s"], words[-1]["e"], 0.6, 0.12), "enabled": True}


def test_retakes_found():
    q = [{"id": "Q1", "text": "What made you choose us?"}]
    ws = W("What made you choose us? Great support honestly. Sorry, again. What made you choose us? The price.")
    assert [m["question_id"] for m in find_questions(ws, q)] == ["Q1", "Q1"]


def test_best_answer_per_question_and_target():
    good = clip("answer", "Q1", W("We switched because support answered within minutes every single time we asked anything"), ["O1"])
    ums = clip("answer", "Q1", W("um so uh it was um like the uh thing um you know with um the stuff", filler={"um", "uh"}))
    q2 = clip("answer", "Q2", W("It saves our team about two hours every day on reporting and follow up work"))
    qs = clip("question", "Q1", W("What made you choose us?"))
    clips = [qs, good, ums, q2]
    select_best(clips, target_s=60, by_question=True)
    assert good["enabled"] and q2["enabled"] and not ums["enabled"] and not qs["enabled"]
    assert good.get("best") and good["score"] > ums["score"]
    # tight target keeps only what fits
    select_best(clips, target_s=4, by_question=True)
    assert sum(c["enabled"] for c in clips) == 1


def test_no_questions_picks_moments():
    ws = W("This is the first idea and it is a pretty solid one overall.") + \
         W("um uh um so uh yeah um.", t0=6, filler={"um", "uh"}) + \
         W("And here is a second really clear point about what we built.", t0=12)
    chunks = chunk_span(ws, 0, len(ws))
    assert len(chunks) == 3
    clips = [clip("unmatched", None, ws[a:b]) for a, b in chunks]
    select_best(clips, target_s=None, by_question=False)
    assert [c["enabled"] for c in clips] == [True, False, True]


def test_hallucinations_dropped_where_no_voice_heard():
    from studio.transcribe import drop_unheard
    tr = {"segments": [{"s": 8.0, "e": 9.0, "text": "Thank you."}, {"s": 50.0, "e": 52.0, "text": "Maybe it's overheating."},
                       {"s": 60.0, "e": 61.0, "text": "Thank you."}],
          "words": [{"w": "Thank", "s": 8.1, "e": 8.4}, {"w": "you.", "s": 8.4, "e": 8.8},
                    {"w": "Maybe", "s": 50.1, "e": 50.4}, {"w": "Thank", "s": 60.1, "e": 60.4}]}
    drop_unheard(tr, {"speech": [[49.5, 52.5], [59.8, 61.2]]})
    assert [s["s"] for s in tr["segments"]] == [50.0, 60.0]
    assert [w["s"] for w in tr["words"]] == [50.1, 60.1]


def test_music_bed_sound_labels():
    from studio.analyze import summarize_sounds
    win = [{"s": i * 0.75, "e": i * 0.75 + 1.5, "labels": [["music", 0.8], ["ringtone", 0.9]]} for i in range(10)]
    win += [{"s": 8 + i * 0.75, "e": 9.5 + i * 0.75, "labels": [["music", 0.4], ["hammer", 0.6]]} for i in range(3)]
    out = summarize_sounds(win)
    assert [e["label"] for e in out["events"]] == ["hammer"] and out["music_ratio"] > 0.9
