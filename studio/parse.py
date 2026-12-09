"""Stage 2b: parse transcripts into clips by survey question and objective,
then build the rough cut (dead air, fillers and stutters removed).

Rough cut model (work/roughcut.json):
    clips[]: one per answer (or question) span
        id, media, kind ("answer" | "question" | "unmatched"), question_id,
        objectives[], enabled, start, end, words[] (w, s, e, filler?),
        pieces[]: [in, out] source-time ranges that are kept
    The player edits pieces directly; renders concatenate enabled clips' pieces
    in list order.
"""
from __future__ import annotations

import difflib
import re
from datetime import datetime, timezone

from .project import Project

HARD_FILLERS = {"um", "uh", "erm", "er", "ah", "hmm", "mm", "uhm", "umm", "uhh", "mhm"}
SOFT_FILLERS = {"like", "you know", "i mean", "sort of", "kind of", "basically", "literally"}
STOP = {"the", "a", "an", "and", "or", "to", "of", "in", "on", "is", "it", "you", "your",
        "do", "does", "did", "what", "how", "why", "that", "this", "for", "with", "are",
        "be", "can", "would", "about", "me", "i", "we", "so"}


def norm(t: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", "", t.lower()).strip()


def tokens(t: str) -> list[str]:
    return [x for x in norm(t).split() if x]


# --- question matching --------------------------------------------------------

def _score(q_toks: list[str], window: list[str]) -> float:
    if not window:
        return 0.0
    ratio = difflib.SequenceMatcher(None, q_toks, window, autojunk=False).ratio()
    qc = {t for t in q_toks if t not in STOP} or set(q_toks)
    overlap = len(qc & set(window)) / len(qc)
    return 0.5 * ratio + 0.5 * overlap


def find_questions(words: list[dict], questions: list[dict], threshold: float = 0.6) -> list[dict]:
    """Locate every time each survey question is asked (retakes and multiple
    interviews included). Returns non-overlapping matches sorted by time:
    {question_id, i0, i1 (word index range), score}."""
    wt = [norm(w["w"]) for w in words]
    cands = []
    for q in questions:
        qt = tokens(q["text"])
        n = len(qt)
        if not n:
            continue
        content = {t for t in qt if t not in STOP} or set(qt)
        for size in sorted({max(2, n - 2), n, n + 2}):
            for i in range(0, max(1, len(wt) - size + 1)):
                win = wt[i:i + size]
                if len(content & set(win)) / len(content) < 0.4:  # cheap prefilter
                    continue
                sc = _score(qt, win)
                if sc >= threshold:
                    cands.append((sc, q["id"], qt, i, i + size))
    cands.sort(key=lambda c: -c[0])
    taken: list[tuple[int, int]] = []
    matches = []
    for sc, qid, qt, i0, i1 in cands:
        if any(i0 < b and a < i1 for a, b in taken):
            continue
        taken.append((i0, i1))
        while i0 < i1 - 1 and wt[i0] not in qt:  # trim edges not in the question
            i0 += 1
        while i1 > i0 + 1 and wt[i1 - 1] not in qt:
            i1 -= 1
        j = i1 - 1  # extend to the "?" that ends the asked sentence
        while j < min(len(words) - 1, i1 + 4) and not words[j]["w"].rstrip().endswith("?"):
            j += 1
        if words[j]["w"].rstrip().endswith("?"):
            i1 = j + 1
        matches.append({"question_id": qid, "i0": i0, "i1": i1, "score": round(sc, 3)})
    matches.sort(key=lambda m: m["i0"])
    return matches


def chunk_span(words: list[dict], i0: int, i1: int, max_s: float = 30.0,
               pause_s: float = 0.9) -> list[tuple[int, int]]:
    """Split a long stretch of speech (no question to anchor it) into
    sentence-sized moments at long pauses or sentence ends."""
    out, a = [], i0
    for i in range(i0 + 1, i1):
        gap = words[i]["s"] - words[i - 1]["e"]
        sentence_end = words[i - 1]["w"].rstrip().endswith((".", "!", "?"))
        long = words[i - 1]["e"] - words[a]["s"]
        if (gap >= pause_s and long >= 1.5) or gap >= 2.0 or (sentence_end and long >= max_s * 0.5) or long >= max_s:
            out.append((a, i))
            a = i
    out.append((a, i1))
    return out


def normalize_questions(raw) -> list[dict]:
    out = []
    for i, q in enumerate(raw or []):
        if isinstance(q, str):
            q = {"text": q}
        out.append({"id": q.get("id") or f"Q{i + 1}", "text": q["text"]})
    return out


def normalize_objectives(raw) -> list[dict]:
    out = []
    for i, o in enumerate(raw or []):
        if isinstance(o, str):
            o = {"label": o}
        kws = o.get("keywords") or [t for t in tokens(o["label"]) if t not in STOP and len(t) > 2]
        out.append({"id": o.get("id") or f"O{i + 1}", "label": o["label"],
                    "keywords": [k.lower() for k in kws]})
    return out


def tag_objectives(text: str, objectives: list[dict]) -> list[str]:
    toks = set(tokens(text))
    low = norm(text)
    hits = []
    for o in objectives:
        n = sum(1 for k in o["keywords"] if (k in toks if " " not in k else k in low))
        if n and n / max(1, len(o["keywords"])) >= 0.25 or n >= 2:
            hits.append(o["id"])
    return hits


# --- rough cut ----------------------------------------------------------------

def mark_fillers(words: list[dict], remove_soft: bool = False) -> None:
    for i, w in enumerate(words):
        t = norm(w["w"])
        if t in HARD_FILLERS:
            w["filler"] = "hard"
        elif t == "like" and remove_soft:
            w["filler"] = "soft"
        elif i and t and t == norm(words[i - 1]["w"]) and t not in {"that", "had", "very"}:
            # "I I think" stutter: drop the first copy, keep the second
            words[i - 1].setdefault("filler", "repeat")


def build_pieces(words: list[dict], start: float, end: float, min_silence: float,
                 pad: float) -> list[list[float]]:
    """Keep ranges around non-filler words. Short pauses are kept; pauses
    longer than `min_silence` are collapsed to `pad` either side. A removed
    filler always forces a cut, trimmed tight to the filler's edges."""
    pieces: list[list[float]] = []
    filler_since = None  # (start, end) of fillers since the last kept word
    for w in words:
        if w.get("filler"):
            filler_since = (filler_since[0] if filler_since else w["s"], w["e"])
            continue
        a, b = max(start, w["s"] - pad), min(end, w["e"] + pad)
        if filler_since:
            a = max(a, filler_since[1])
            if pieces:
                pieces[-1][1] = min(pieces[-1][1], filler_since[0])
            pieces.append([a, b])
        elif pieces and a - pieces[-1][1] < max(0.0, min_silence - 2 * pad):
            pieces[-1][1] = max(pieces[-1][1], b)
        else:
            if pieces and a < pieces[-1][1]:
                a = pieces[-1][1]
            pieces.append([a, b])
        filler_since = None
    if filler_since and pieces:
        pieces[-1][1] = min(pieces[-1][1], filler_since[0])
    return [[round(a, 3), round(b, 3)] for a, b in pieces if b - a > 0.05]


def clean_pieces(words: list[dict], start: float, end: float, cfg: dict, energy=None) -> list[list[float]]:
    """build_pieces, then the editor's pass: no micro-pieces or pointless cuts,
    and every cut point moved into the quietest moment nearby."""
    from . import edit
    pieces = build_pieces(words, start, end, cfg["min_silence_s"], cfg["pad_s"])
    if not cfg.get("clean_cuts", True):
        return pieces
    return edit.snap_to_quiet(edit.refine_pieces(pieces, words), words, energy)


def score_clip(c: dict) -> float:
    """0..1+: fluent, confident, well-sized answers that hit an objective,
    start cleanly, finish their thought and are delivered at a confident pace
    rank highest."""
    from . import edit
    ws = c["words"]
    n = len(ws) or 1
    fillers = sum(1 for w in ws if w.get("filler") in ("hard", "soft", "repeat", "restart"))
    fluency = 1 - min(1.0, fillers / n * 4)
    conf = sum(w.get("p", 0.9) for w in ws) / n
    dur = sum(b - a for a, b in c["pieces"])
    if dur < 3 or n < 8:
        length = 0.1
    elif dur <= 40:
        length = 1.0 if dur >= 8 else 0.5 + (dur - 3) / 10
    else:
        length = max(0.2, 1 - (dur - 40) / 80)
    bonus = min(0.3, 0.15 * len(c.get("objectives") or []))
    whole = edit.completeness(ws)
    delivery = edit.pace(ws, dur)
    bonus += 0.05 * edit.hook(ws) * fluency  # a strong opening line, if it's delivered cleanly
    return round(0.3 * fluency + 0.15 * conf + 0.35 * length + 0.12 * whole + 0.08 * delivery + bonus, 3)


def select_best(clips: list[dict], target_s: float | None, by_question: bool) -> None:
    """Switch on only the best moments. With questions: the best answer to
    each question first, then runners-up round-robin, until the target length.
    Without: the highest-scoring moments, kept in shooting order."""
    cands = [c for c in clips if c["kind"] != "question" and c["pieces"]]
    for c in cands:
        c["score"] = score_clip(c)
    from . import edit
    edit.dedupe_retakes(cands)
    cands = [c for c in cands if not c.get("retake_of")]
    for c in clips:
        c["enabled"] = False
    if not cands:
        return
    budget = target_s if target_s else float("inf")
    total = 0.0

    def take(c):
        nonlocal total
        d = sum(b - a for a, b in c["pieces"])
        if total + d > budget * 1.1 and total > 0:
            return False
        c["enabled"] = True
        total += d
        return True
    if by_question:
        groups: dict = {}
        for c in cands:
            if c["kind"] == "answer":
                groups.setdefault(c["question_id"], []).append(c)
        ranked = [sorted(g, key=lambda c: -c["score"]) for g in groups.values()]
        for c in [g[0] for g in ranked]:  # one best answer per question
            c["best"] = True
            take(c)
        if target_s:
            rnd = 1
            while total < budget and any(len(g) > rnd for g in ranked):
                for g in ranked:
                    if len(g) > rnd and g[rnd]["score"] >= 0.5 and total < budget:
                        take(g[rnd])
                rnd += 1
        else:  # no target: every decent answer
            for g in ranked:
                for c in g[1:]:
                    if c["score"] >= 0.6:
                        take(c)
    else:
        for c in sorted(cands, key=lambda c: -c["score"]):
            if total >= budget:
                break
            if c["score"] >= (0.45 if target_s else 0.6):
                take(c)


def parse(project: Project, order: str | None = None, log=print) -> dict:
    brief = project.brief
    cfg = brief["rough_cut"]
    questions = normalize_questions(brief.get("survey_questions"))
    objectives = normalize_objectives(brief.get("objectives"))
    media = [m for m in project.read_json(project.media_index_path, []) or []]
    media_all = {m["id"]: m for m in media}
    from . import edit
    project.set_stage("parse", "running")
    clips = []
    for m in media:
        tr = project.read_json(project.transcript_path(m["id"]))
        if not tr or not tr["words"]:
            continue
        words = [dict(w) for w in tr["words"]]
        if cfg.get("remove_fillers", True):
            mark_fillers(words, remove_soft=cfg.get("remove_soft_fillers", False))
        found = find_questions(words, questions) if questions else []
        # boundaries: [question span][answer span][question span][answer span]...
        spans = []
        cursor = 0
        for f in found:
            if f["i0"] > cursor:
                spans.append(("unmatched" if not spans else "answer",
                              spans[-1][3] if spans else None, cursor, f["i0"]))
            spans.append(("question", f["question_id"], f["i0"], f["i1"]))
            cursor = f["i1"]
        if cursor < len(words):
            spans.append(("answer" if found else "unmatched",
                          found[-1]["question_id"] if found else None, cursor, len(words)))
        # attach answer spans to the most recent question; split question-less
        # stretches into sentence-sized moments so the best ones can be picked
        expanded = []
        for kind, qid, i0, i1 in spans:
            if kind == "unmatched":
                expanded += [(kind, None, a, b) for a, b in chunk_span(words, i0, i1)]
            else:
                expanded.append((kind, qid, i0, i1))
        if cfg.get("remove_fillers", True):
            edit.mark_retakes(words)
        energy = edit.energy_for(project, m, media_all) if cfg.get("clean_cuts", True) else None
        last_q = None
        for kind, qid, i0, i1 in expanded:
            if kind == "question":
                last_q = qid
            elif kind == "answer":
                qid = last_q
            ws = words[i0:i1]
            if not ws:
                continue
            if kind != "question" and cfg.get("remove_fillers", True):
                edit.mark_edit_words(ws)
                edit.trim_fragment(ws)
            s0 = ws[0]["s"]
            s1 = ws[-1]["e"]
            text = " ".join(w["w"] for w in ws)
            clip = {
                "id": f"{m['id']}-{len(clips) + 1:03d}",
                "media": m["id"],
                "kind": kind,
                "question_id": qid,
                "objectives": tag_objectives(text, objectives) if kind != "question" else [],
                "enabled": kind != "question",
                "start": s0, "end": s1,
                "text": text,
                "words": ws,
                "pieces": clean_pieces(ws, s0 - 0.3, s1 + 0.3, cfg, energy),
            }
            clips.append(clip)
    target = brief.get("target_length_s")
    if brief.get("pick_best", True):
        select_best(clips, float(target) if target else None, bool(questions))
    order = order or ("by_question" if questions else "chronological")
    if order == "by_question":
        qpos = {q["id"]: i for i, q in enumerate(questions)}
        clips.sort(key=lambda c: (qpos.get(c["question_id"], len(qpos)),
                                  0 if c["kind"] == "question" else 1,
                                  media_order(media, c["media"]), c["start"]))
    rc = {
        "version": 1,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "order": order,
        "questions": questions,
        "objectives": objectives,
        "settings": cfg,
        "target_length_s": target,
        "approved": False,
        "clips": clips,
    }
    project.write_json(project.roughcut_path, rc)
    stats = summarize(rc, media)
    project.set_stage("parse", "done", **stats)
    project.set_stage("rough_cut", "awaiting_approval")
    log(f"{stats['clips']} clips, {stats['raw_s']:.1f}s of speech cut to {stats['cut_s']:.1f}s")
    return rc


def media_order(media: list[dict], mid: str) -> int:
    for i, m in enumerate(media):
        if m["id"] == mid:
            return i
    return len(media)


def summarize(rc: dict, media: list[dict] | None = None) -> dict:
    on = [c for c in rc["clips"] if c["enabled"]]
    return {"clips": len(rc["clips"]), "enabled": len(on),
            "raw_s": round(sum(c["end"] - c["start"] for c in rc["clips"]), 2),
            "cut_s": round(sum(b - a for c in on for a, b in c["pieces"]), 2)}
