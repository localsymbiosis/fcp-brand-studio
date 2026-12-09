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


LEAD_INS = {"so", "and", "but", "well", "okay", "ok", "yeah", "right", "anyway", "now", "also", "basically"}
ENDS = (".", "!", "?")


def sentences(words: list[dict], pause_s: float = 0.7) -> list[tuple[int, int]]:
    """[i0, i1) word ranges of sentences: punctuation or a long pause ends one."""
    out, a = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or words[i - 1]["w"].rstrip().endswith(ENDS) or words[i]["s"] - words[i - 1]["e"] >= pause_s:
            out.append((a, i))
            a = i
    return [x for x in out if x[1] > x[0]]


def mark_retakes(words: list[dict]) -> int:
    """A speaker who restarts a line ("We started in— We started in 2019 with...")
    leaves a false start: when a sentence's opening is repeated by one of the
    next two sentences, drop the earlier take and keep the later one."""
    sents = sentences(words)
    toks = [tokens(" ".join(w["w"] for w in words[a:b])) for a, b in sents]
    n = 0
    for k, (a, b) in enumerate(sents):
        t = toks[k]
        if len(t) < 2:
            continue
        for j in (k + 1, k + 2):
            if j >= len(sents) or len(toks[j]) < 2:
                continue
            head = t[:8]
            other = toks[j][:len(head)]
            if len(head) >= 3 or len(toks[j]) > len(t):
                if difflib.SequenceMatcher(None, head, other).ratio() >= 0.75 and len(toks[j]) >= len(t) * 0.6:
                    for w in words[a:b]:
                        w.setdefault("filler", "retake")
                    n += 1
                    break
    return n


def trim_edges(ws: list[dict]) -> None:
    """Start a soundbite clean (no leading "So," / "And") and end it on a
    finished sentence when the last one trails off."""
    live = [w for w in ws if not w.get("filler")]
    if len(live) >= 6:
        for w in live[:2]:
            if norm(w["w"]) in LEAD_INS:
                w["filler"] = "lead"
            else:
                break
    live = [w for w in ws if not w.get("filler")]
    if len(live) >= 10 and not live[-1]["w"].rstrip().endswith(ENDS):
        ends = [i for i, w in enumerate(live) if w["w"].rstrip().endswith(ENDS)]
        if ends and ends[-1] >= len(live) * 0.5 and len(live) - 1 - ends[-1] <= 12:
            for w in live[ends[-1] + 1:]:
                w["filler"] = "tail"


def smooth_pieces(pieces: list[list[float]], min_gap: float = 0.2, min_len: float = 0.5,
                  bridge: float = 0.7, removed: list[tuple[float, float]] = ()) -> list[list[float]]:
    """No choppy micro-edits: a cut that removes under `min_gap` of pause plays
    through (a tiny jump in the picture looks like a glitch), and a sliver
    shorter than `min_len` joins its nearest neighbour across a short pause.
    Never joins across a removed word (`removed` spans)."""
    def clear(a, b):
        return not any(s < b and e > a for s, e in removed)
    out: list[list[float]] = []
    for a, b in pieces:
        if out and a - out[-1][1] < min_gap and clear(out[-1][1], a):
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    i = 0
    while i < len(out):
        a, b = out[i]
        if b - a < min_len and len(out) > 1:
            gl = a - out[i - 1][1] if i and clear(out[i - 1][1], a) else 1e9
            gr = out[i + 1][0] - b if i + 1 < len(out) and clear(b, out[i + 1][0]) else 1e9
            if min(gl, gr) <= bridge:
                if gl <= gr:
                    out[i - 1][1] = b
                else:
                    out[i + 1][0] = a
                del out[i]
                continue
        i += 1
    return out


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
    return [[round(a, 3), round(b, 3)] for a, b in smooth_pieces(
        pieces, removed=[(w["s"], w["e"]) for w in words if w.get("filler")]) if b - a > 0.05]


def score_clip(c: dict) -> float:
    """0..1+: fluent, confident, well-sized answers that hit an objective rank
    highest."""
    ws = c["words"]
    n = len(ws) or 1
    fillers = sum(1 for w in ws if w.get("filler"))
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
    live = [w for w in ws if not w.get("filler")]
    craft = 0.0  # editorial qualities, worth only as much as the delivery is fluent
    # finished thought: ends on a full stop, not mid-sentence
    if live and live[-1]["w"].rstrip().endswith(ENDS):
        craft += 0.06
    # natural pace: not rushed, not dragging (words per kept second)
    wps = len(live) / dur if dur else 0
    if 1.8 <= wps <= 3.8:
        craft += 0.05
    # a strong opening line: numbers, "you", contrast and stakes words
    head = tokens(" ".join(w["w"] for w in live[:14]))
    if any(t.isdigit() or t in HOOKS for t in head):
        craft += 0.05
    bonus += craft * fluency
    retakes = sum(1 for w in ws if w.get("filler") == "retake")
    bonus -= min(0.15, retakes / n * 0.5)
    return round(0.35 * fluency + 0.2 * conf + 0.45 * length + bonus, 3)


HOOKS = {"you", "your", "never", "always", "secret", "mistake", "mistakes", "best", "worst", "why",
         "how", "most", "first", "biggest", "but", "actually", "truth", "problem", "favourite", "favorite"}


def similar(a: dict, b: dict) -> float:
    """Word overlap of two moments (0..1): the same line said in two takes."""
    def bag(c):
        return {t for t in tokens(c.get("text") or " ".join(w["w"] for w in c["words"])) if t not in STOP}
    ta, tb = bag(a), bag(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def select_best(clips: list[dict], target_s: float | None, by_question: bool) -> None:
    """Switch on only the best moments. With questions: the best answer to
    each question first, then runners-up round-robin, until the target length.
    Without: the highest-scoring moments, kept in shooting order."""
    cands = [c for c in clips if c["kind"] != "question" and c["pieces"]]
    for c in cands:
        c["score"] = score_clip(c)
    for c in clips:
        c["enabled"] = False
    if not cands:
        return
    budget = target_s if target_s else float("inf")
    total = 0.0

    picked: list[dict] = []

    def take(c):
        nonlocal total
        if any(o.get("question_id") == c.get("question_id") and similar(c, o) >= 0.7 for o in picked):  # another take of a line already in
            return False
        d = sum(b - a for a, b in c["pieces"])
        if total + d > budget * 1.1 and total > 0:
            return False
        c["enabled"] = True
        picked.append(c)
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
    project.set_stage("parse", "running")
    clips = []
    for m in media:
        tr = project.read_json(project.transcript_path(m["id"]))
        if not tr or not tr["words"]:
            continue
        words = [dict(w) for w in tr["words"]]
        if cfg.get("remove_fillers", True):
            mark_fillers(words, remove_soft=cfg.get("remove_soft_fillers", False))
        if cfg.get("remove_retakes", True):
            mark_retakes(words)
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
        last_q = None
        for kind, qid, i0, i1 in expanded:
            if kind == "question":
                last_q = qid
            elif kind == "answer":
                qid = last_q
            ws = words[i0:i1]
            if not ws:
                continue
            if kind != "question" and cfg.get("clean_edges", True):
                trim_edges(ws)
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
                "pieces": build_pieces(ws, s0 - 0.3, s1 + 0.3, cfg["min_silence_s"], cfg["pad_s"]),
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
