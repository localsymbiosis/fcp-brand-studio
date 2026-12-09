import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

import pytest

from studio import ingest, parse, render, transcribe
from studio.project import Project
from studio.server import serve

HAVE_FF = shutil.which("ffmpeg") and shutil.which("espeak-ng")
pytestmark = pytest.mark.skipif(not HAVE_FF, reason="needs ffmpeg + espeak-ng")

LINES = [  # (speaker voice, text, silence after)
    ("en-us+m3", "What made you choose our product over the alternatives?", 0.4),
    ("en-us+f2", "Um, honestly it was the price. Uh, and the support team was really responsive.", 1.5),
    ("en-us+f2", "I I think that made the difference for our company.", 1.5),
    ("en-us+m3", "How has it changed your daily workflow?", 0.4),
    ("en-us+f2", "We save about two hours a day. Um, the reports are automatic now.", 1.5),
]
LEAD = 1.9  # 0.4s silence + 0.03 clap + 1.5s silence (approx)


def sh(*cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def dur(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout)


@pytest.fixture(scope="module")
def footage(tmp_path_factory):
    d = tmp_path_factory.mktemp("fx")
    parts, words, t = [], [], 0.0

    def sil(name, s):
        f = d / name
        sh("ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono", "-t", str(s), str(f))
        return f
    sh("ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=2000:d=0.03,volume=8",
       "-ar", "22050", "-ac", "1", str(d / "clap.wav"))
    parts += [sil("s0.wav", 0.4), d / "clap.wav", sil("s1.wav", 1.5)]
    t = sum(dur(p) for p in parts)
    for i, (voice, text, gap) in enumerate(LINES):
        f = d / f"l{i}.wav"
        sh("espeak-ng", "-v", voice, "-s", "150", "-w", str(f), text)
        L = dur(f)
        toks = text.split()
        # fake word timings spread over the spoken part (espeak pads ~0.1s)
        span = L - 0.2
        weights = [len(x) + 2 for x in toks]
        acc = t + 0.1
        for tok, wgt in zip(toks, weights):
            wd = span * wgt / sum(weights)
            words.append({"w": tok, "s": round(acc, 3), "e": round(acc + wd * 0.85, 3), "p": 0.9})
            acc += wd
        parts.append(f)
        parts.append(sil(f"g{i}.wav", gap))
        t += L + gap
    (d / "l.txt").write_text("".join(f"file '{p}'\n" for p in parts))
    sh("ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(d / "l.txt"),
       "-ar", "48000", str(d / "interview.wav"))
    D = dur(d / "interview.wav")
    sh("ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=640x360:r=30:d={D}",
       "-i", str(d / "interview.wav"), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-shortest", str(d / "cam_A001.mp4"))
    sh("ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "1.25",
       str(d / "lead.wav"))
    sh("ffmpeg", "-y", "-v", "error", "-i", str(d / "lead.wav"), "-i", str(d / "interview.wav"),
       "-filter_complex", "[0][1]concat=n=2:v=0:a=1", str(d / "zoom_A001.wav"))
    return d, words


@pytest.fixture(scope="module")
def project(footage, tmp_path_factory):
    d, words = footage
    p = Project.init(tmp_path_factory.mktemp("proj") / "Interview")
    shutil.copy(d / "cam_A001.mp4", p.dir("raw"))
    shutil.copy(d / "zoom_A001.wav", p.dir("raw"))
    p.write_json(p.brief_path, {
        "title": "Test",
        "survey_questions": [q for _, q, _ in (LINES[0], LINES[3])],
        "objectives": [{"label": "Price / value", "keywords": ["price", "cost", "value"]},
                       {"label": "Time saved", "keywords": ["hours", "time", "save", "automatic"]}],
    })
    ingest.ingest(p, log=lambda *_: None)

    def fake_engine(wav):  # clean recorder audio starts 1.25s earlier than the camera
        return {"language": "en", "segments": [],
                "words": [dict(w, s=w["s"] + 1.25, e=w["e"] + 1.25) for w in words]}
    transcribe.transcribe(p, engine=fake_engine, log=lambda *_: None)
    parse.parse(p, log=lambda *_: None)
    return p


def test_folder_layout(project):
    for f in ("raw", "references", "broll", "deliverables", "work"):
        assert project.dir(f).is_dir()


def test_ingest_probes_and_proxies(project):
    media = project.read_json(project.media_index_path)
    cam = next(m for m in media if m["kind"] == "video")
    assert cam["width"] == 640 and cam["fps"] == 30
    assert (project.root / cam["proxy"]).exists()
    assert (project.root / cam["wav"]).exists()


def test_external_audio_synced(project):
    media = project.read_json(project.media_index_path)
    cam = next(m for m in media if m["kind"] == "video")
    assert cam["synced_audio"]["offset"] == pytest.approx(-1.25, abs=0.02)


def test_transcript_in_camera_time(project, footage):
    _, words = footage
    media = project.read_json(project.media_index_path)
    cam = next(m for m in media if m["kind"] == "video")
    tr = project.read_json(project.transcript_path(cam["id"]))
    assert tr["words"][0]["s"] == pytest.approx(words[0]["s"], abs=0.02)
    # recorder is transcribed once, via its camera clip
    assert len(list((project.work / "transcripts").glob("*.json"))) == 1


def test_clips_by_question(project):
    rc = project.read_json(project.roughcut_path)
    kinds = [(c["kind"], c["question_id"]) for c in rc["clips"]]
    assert ("question", "Q1") in kinds and ("question", "Q2") in kinds
    answers = [c for c in rc["clips"] if c["kind"] == "answer"]
    assert [c["question_id"] for c in answers] == ["Q1", "Q2"]
    assert "price" in answers[0]["text"].lower()
    assert answers[0]["text"].lower().startswith("um")
    # questions are kept but switched off by default
    assert all(not c["enabled"] for c in rc["clips"] if c["kind"] == "question")


def test_objectives_tagged(project):
    rc = project.read_json(project.roughcut_path)
    a1, a2 = [c for c in rc["clips"] if c["kind"] == "answer"]
    assert "O1" in a1["objectives"] and "O2" in a2["objectives"]


def test_fillers_and_dead_air_removed(project):
    rc = project.read_json(project.roughcut_path)
    a1 = next(c for c in rc["clips"] if c["kind"] == "answer")
    def kept(w):
        mid = (w["s"] + w["e"]) / 2
        return any(a <= mid <= b for a, b in a1["pieces"])
    flagged = {w["w"].lower().strip(",."): kept(w) for w in a1["words"] if w.get("filler")}
    assert flagged.get("um") is False and flagged.get("uh") is False
    i_words = [w for w in a1["words"] if w["w"] == "I"]
    assert not kept(i_words[0]) and kept(i_words[1])  # "I I think" stutter
    # 1.5s pause between sentences is collapsed
    gaps = [b[0] - a[1] for a, b in zip(a1["pieces"], a1["pieces"][1:])]
    kept_dur = sum(b - a for a, b in a1["pieces"])
    assert kept_dur < (a1["end"] - a1["start"]) - 1.0
    assert all(g > 0 for g in gaps)


def test_render_and_exports(project):
    out = render.render_preview(project, log=lambda *_: None)
    edl = render.edit_list(project)
    expected = edl[-1]["rec_out"]
    assert dur(out) == pytest.approx(expected, abs=0.25 + 0.04 * len(edl))
    fx = render.export_fcpxml(project)
    import xml.dom.minidom
    doc = xml.dom.minidom.parse(str(fx))
    assert len(doc.getElementsByTagName("asset-clip")) == len(edl)
    e = render.export_edl(project).read_text()
    assert e.count("FROM CLIP NAME") == len(edl)


def test_server_roundtrip(project):
    httpd = serve(project, port=0, open_browser=False)
    import threading
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        data = json.loads(urllib.request.urlopen(base + "/api/project").read())
        rc = data["roughcut"]
        assert "Rough cut" in urllib.request.urlopen(base + "/").read().decode()
        mid = rc["clips"][0]["media"]
        req = urllib.request.Request(base + f"/media/{mid}", headers={"Range": "bytes=0-99"})
        r = urllib.request.urlopen(req)
        assert r.status == 206 and len(r.read()) == 100
        pk = json.loads(urllib.request.urlopen(base + f"/api/peaks/{mid}").read())
        assert pk["rate"] == 100 and max(pk["data"]) > 100
        # edit: disable first answer, save, approve
        rc["clips"][1]["enabled"] = False
        post = lambda path, body: urllib.request.urlopen(urllib.request.Request(
            base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}))
        assert json.loads(post("/api/roughcut", rc).read())["ok"]
        post("/api/notes", {"t": 3.2, "text": "leave the pause"})
        post("/api/approve", {})
        saved = project.read_json(project.roughcut_path)
        assert saved["approved"] and not saved["clips"][1]["enabled"]
        assert project.stage("rough_cut")["status"] == "approved"
        assert project.read_json(project.work / "notes.json")[0]["text"] == "leave the pause"
        # bad payload rejected
        with pytest.raises(urllib.error.HTTPError):
            post("/api/roughcut", {"clips": [{"id": "x", "media": "m", "enabled": True, "pieces": [[5, 1]]}]})
    finally:
        httpd.shutdown()
