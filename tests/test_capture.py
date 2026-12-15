"""Record studio: stills, slideshows, camera takes and voiceovers end up in the cut and the export."""
import json
import shutil
import subprocess
import threading
import urllib.request

import pytest

from studio import capture, music, render
from studio import styles as st
from studio.ingest import ingest, probe
from studio.project import Project

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


@pytest.fixture
def proj(tmp_path):
    p = Project.init(tmp_path / "P")
    ff("-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=4", "-f", "lavfi", "-i", "sine=f=300:d=4",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p.dir("raw") / "cam.mp4"))
    media = ingest(p, log=lambda *_: None)
    p.write_json(p.roughcut_path, {"questions": [], "clips": [
        {"id": "c1", "media": media[0]["id"], "kind": "answer", "enabled": True, "words": [],
         "pieces": [[0.0, 3.0]], "text": "hello"}]})
    return p


def test_stills_slideshow_and_take(proj, tmp_path):
    img = tmp_path / "a.png"
    ff("-f", "lavfi", "-i", "color=c=red:s=800x1000", "-frames:v", "1", str(img))
    got = capture.add_still(proj, img, "My Slide.png")
    assert got["name"] == "My Slide.png" and capture.list_stills(proj)[0]["url"] == "stills/My Slide.png"
    with pytest.raises(ValueError):
        capture.add_still(proj, img, "notes.txt")
    show = capture.slideshow(proj, ["My Slide.png", "../../etc/passwd"], seconds=1.5)
    info = probe(show)
    assert info["has_audio"] and abs(info["duration"] - 1.5) < 0.2 and info["width"] == 1920
    clip = capture.add_to_cut(proj, show, after="c1", transcribe=False, log=lambda *_: None)
    rc = proj.read_json(proj.roughcut_path)
    assert [c["id"] for c in rc["clips"]] == ["c1", clip["id"]]
    # a browser recording: WebM, no audio track -> constant-rate MP4 with silent audio, appended at the end
    up = tmp_path / "up.webm"
    ff("-f", "lavfi", "-i", "testsrc2=s=1280x720:r=24:d=2", "-c:v", "libvpx", "-b:v", "1M", str(up))
    take = capture.finish_take(proj, up, "Take")
    assert take.parent.name == "recordings" and probe(take)["has_audio"]
    capture.add_to_cut(proj, take, transcribe=False, log=lambda *_: None)
    edl = render.edit_list(proj)
    assert len(edl) == 3 and edl[-1]["rec_out"] > 6


def test_voiceover_in_mix_and_export(proj, tmp_path):
    vo = tmp_path / "vo.webm"
    ff("-f", "lavfi", "-i", "sine=f=900:d=1", "-c:a", "libopus", str(vo))
    v = capture.add_voiceover(proj, vo, at=1.0)
    assert music.load_sound(proj)["voiceovers"][0]["id"] == v["id"] and 0.9 < v["dur"] < 1.2
    capture.update_voiceover(proj, v["id"], {"db": -3})
    assert music.load_sound(proj)["voiceovers"][0]["db"] == -3
    out = tmp_path / "mix.wav"
    rc = proj.read_json(proj.roughcut_path)
    music.build_mix(proj, render.edit_list(proj, rc), rc, music.load_sound(proj), out, final=False)
    # the 900 Hz voiceover is in the mix at 1-2 s and not before
    def level(a):
        r = subprocess.run(["ffmpeg", "-v", "info", "-ss", str(a), "-t", "0.8", "-i", str(out), "-af",
                            "highpass=f=700,highpass=f=700,volumedetect", "-f", "null", "-"],
                           capture_output=True, text=True)
        return float(r.stderr.split("mean_volume:")[1].split("dB")[0])
    assert level(1.1) > level(0.1) + 20
    assert probe(out)["duration"] == pytest.approx(3.0, abs=0.1)
    exp = render.render_final(proj, st.project_style(proj, None), {"resolution": "720", "captions": False},
                              log=lambda *_: None)
    assert probe(exp)["has_audio"]
    capture.update_voiceover(proj, v["id"], {"delete": True})
    assert not music.load_sound(proj)["voiceovers"] and not list(capture.vo_dir(proj).glob("*.wav"))


def test_upload_routes(proj, tmp_path):
    from studio.server import serve
    httpd = serve(proj, port=0, open_browser=False)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        img = tmp_path / "b.png"
        ff("-f", "lavfi", "-i", "color=c=blue:s=320x240", "-frames:v", "1", str(img))
        req = urllib.request.Request(base + "/api/capture/still?name=Blue.png", data=img.read_bytes(),
                                     headers={"Content-Type": "image/png"})
        assert json.loads(urllib.request.urlopen(req).read())["name"] == "Blue.png"
        state = json.loads(urllib.request.urlopen(base + "/api/capture").read())
        assert state["stills"][0]["name"] == "Blue.png" and state["cut_length"] == pytest.approx(3.0)
        assert urllib.request.urlopen(base + "/stills/Blue.png").read() == img.read_bytes()
        assert b"Talking head" in urllib.request.urlopen(base + "/studio").read()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/vendor/mp/../../secret")
    finally:
        httpd.shutdown()
