import json
import shutil
import threading
import time
import urllib.parse
import urllib.request

import pytest

from studio import transcribe as tr
from studio.app import Library, browse, serve_app

from .test_pipeline import HAVE_FF, footage  # noqa: F401

pytestmark = pytest.mark.skipif(not HAVE_FF, reason="needs ffmpeg + espeak-ng")


def test_new_project_flow(footage, tmp_path, monkeypatch):
    d, words = footage
    home = tmp_path / "home"
    shoot = home / "Movies" / "Shoot" / "Card A"
    shoot.mkdir(parents=True)
    shutil.copy(d / "cam_A001.mp4", shoot)
    shutil.copy(d / "zoom_A001.wav", shoot.parent)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(tr, "best_backend", lambda quiet=True: ("fake", "x"))
    monkeypatch.setitem(tr.BACKENDS, "fake", lambda wav, m, l, cb=None, **kw: {
        "language": "en", "segments": [],
        "words": [dict(w, s=w["s"] + 1.25, e=w["e"] + 1.25) for w in words]})
    lib = Library(home / "Movies" / "Brand Studio Projects")
    httpd = serve_app(lib, port=0, open_browser=False)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    get = lambda p: json.loads(urllib.request.urlopen(base + urllib.parse.quote(p, safe="/?=&")).read())
    post = lambda p, b: urllib.request.urlopen(urllib.request.Request(
        base + p, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}))
    try:
        b = get("/api/browse?path=" + str(home / "Movies"))
        assert any(x["name"] == "Shoot" for x in b["dirs"])
        assert get("/api/count?path=" + str(shoot.parent))["files"] == 2
        # outside home is refused (falls back to home)
        assert get("/api/browse?path=/etc")["path"] == str(home)
        slug = json.loads(post("/api/projects", {
            "title": "Customer stories",
            "survey_questions": "What made you choose our product over the alternatives?\n"
                                "How has it changed your daily workflow?",
            "objectives": "Price value\nTime saved hours",
            "footage": [str(shoot / "cam_A001.mp4"), str(shoot.parent / "zoom_A001.wav")]}).read())["slug"]
        for _ in range(120):
            job = get(f"/api/projects/{slug}/job")
            if job["status"] != "running":
                break
            time.sleep(0.25)
        assert job["status"] == "done", job
        proj = get("/api/library")["projects"][0]
        assert proj["stats"]["enabled"] == 2
        # originals are linked, not copied
        raw = lib.root / slug / "raw"
        assert (raw / "cam_A001.mp4").is_symlink()
        assert sorted(x.name for x in raw.iterdir()) == ["cam_A001.mp4", "zoom_A001.wav"]
        # a whole folder still works
        slug2 = json.loads(post("/api/projects", {"title": "Folder", "footage": str(shoot.parent),
                                                  "performance": "fast"}).read())["slug"]
        assert (lib.root / slug2 / "raw" / "Shoot" / "Card A" / "cam_A001.mp4").is_symlink()
        # per-project player + API
        assert "obCINE" in urllib.request.urlopen(base + f"/p/{slug.replace(' ', '%20')}/").read().decode()
        rc = get(f"/p/{slug}/api/project")["roughcut"]
        assert [c["question_id"] for c in rc["clips"] if c["kind"] == "answer"] == ["Q1", "Q2"]
        # bad footage folder
        with pytest.raises(urllib.error.HTTPError):
            post("/api/projects", {"title": "x", "footage": str(home / "nope")})
    finally:
        httpd.shutdown()


def test_stale_job_and_delete(tmp_path, monkeypatch):
    home = tmp_path / "home"
    clip = home / "Movies" / "x.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"not really a video")
    monkeypatch.setenv("HOME", str(home))
    lib = Library(home / "Movies" / "Brand Studio Projects")
    p = lib.create({"title": "Stale", "footage": [str(clip)]})
    p.write_json(p.work / "job.json", {"status": "running", "progress": 0.25})
    assert lib.job(p)["status"] == "error"  # no live thread -> offer Try again
    lib.delete(p)
    assert not p.root.exists() and clip.exists()  # original untouched
