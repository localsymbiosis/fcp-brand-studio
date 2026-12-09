import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from studio import render, styles

from .test_pipeline import HAVE_FF, dur, footage, project  # noqa: F401

pytestmark = pytest.mark.skipif(not HAVE_FF, reason="needs ffmpeg + espeak-ng")


@pytest.fixture
def kit(tmp_path):
    kits = styles.Kits(tmp_path / "lib")
    k = kits.save({"name": "Acme", "colors": {"accent": "#ff5500", "background": "#101820"},
                   "grade": "warm-film", "end_card": {"enabled": True, "text": "acme.co", "seconds": 2}})
    logo = tmp_path / "logo.png"
    Image.new("RGBA", (400, 200), (255, 85, 0, 255)).save(logo)
    k = kits.add_file(k["id"], logo, "logo")
    fonts = [f for f in Path("/usr/share/fonts").rglob("*.ttf")]
    if fonts:
        k = kits.add_file(k["id"], fonts[0], "font_heading")
    return kits, k


def test_kit_roundtrip(kit):
    kits, k = kit
    assert k["id"] == "acme" and k["logo"] == "logo.png"
    assert kits.list()[0]["name"] == "Acme"
    assert (kits.path("acme") / "logo.png").exists()
    if k["fonts"]["heading"]:
        assert k["fonts"]["heading"]["family"]  # read from the font's name table


def test_ass_has_captions_and_titles(project, kit):
    kits, k = kit
    project.write_json(project.brief_path, {**project.read_json(project.brief_path), "brand_kit": k["id"]})
    st = styles.project_style(project, kits)
    assert st["kit_data"]["name"] == "Acme" and st["grade_used"] == "warm-film"
    rc = project.read_json(project.roughcut_path)
    for c in rc["clips"]:
        c["enabled"] = c["kind"] == "answer"
    project.write_json(project.roughcut_path, rc)
    edl = render.edit_list(project, rc)
    ass = styles.build_ass(edl, {c["id"]: c for c in rc["clips"]}, rc["questions"], st, 1920, 1080)
    assert ass.count("Style: Title") == 1 and "What made you choose" in ass
    assert ass.count(",Caption,") > 3 and "\\kf" in ass


def test_final_export(project, kit):
    kits, k = kit
    project.write_json(project.brief_path, {**project.read_json(project.brief_path), "brand_kit": k["id"]})
    st = styles.project_style(project, kits)
    seen = []
    out = render.render_final(project, st, {"resolution": "720", "quality": "standard"},
                              progress=seen.append, log=lambda *_: None)
    total = render.edit_list(project)[-1]["rec_out"] + 2
    assert out.exists() and out.suffix == ".mp4"
    assert dur(out) == pytest.approx(total, abs=0.6)
    h = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=height",
                        "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.strip()
    assert h == "720" and seen and seen[-1] > 0.9
    # last frame is the end card (kit background), first frame has the orange logo top-right
    fr = out.parent / "f.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "0.5", "-i", str(out), "-frames:v", "1", str(fr)], check=True)
    im = Image.open(fr).convert("RGB")
    W, H = im.size
    r, g, b = im.getpixel((int(W * 0.9), int(H * 0.08)))
    assert r > 200 and 40 < g < 130 and b < 60
