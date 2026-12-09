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
