"""Kinds of video, and the music choices that go with them.

  talking       people on camera: transcribe, find the questions, cut dead air
  music_video   a song plays uninterrupted, the footage is cut to its beat; no transcription
  broll         no one talking: shots cut to music, or to an even pace with their own sound
  presentation  slides (PDF, Keynote, PowerPoint or images) to narrate over in the Record studio

Music comes from one of three places, picked per project and changeable later:
  own       an audio file of the user's (their own track)
  epidemic  found on Epidemic Sound from the brief (needs the key)
  none      no music at all
"""
from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .project import Project

MODES = {
    "talking": {"label": "Talking head", "transcribe": True, "music": "epidemic"},
    "music_video": {"label": "Music video", "transcribe": False, "music": "own"},
    "broll": {"label": "No talking", "transcribe": False, "music": "epidemic"},
    "presentation": {"label": "Presentation", "transcribe": False, "music": "none"},
}
MUSIC_SOURCES = ("own", "epidemic", "none")
SLIDE_EXT = {".pdf", ".key", ".pptx", ".ppt", ".odp"}
NO_MUSIC_BPM = 100.0   # the pace of a cut with no song: a shot every 2–8 "beats" of this tempo
SOCIAL_LENGTHS = (30, 45, 60, 90, 120)


def mode_of(brief: dict) -> str:
    m = brief.get("mode") or "talking"
    return m if m in MODES else "talking"


def music_source(brief: dict) -> str:
    if brief.get("music") is False:
        return "none"
    s = brief.get("music_source")
    return s if s in MUSIC_SOURCES else MODES[mode_of(brief)]["music"]


# --- your own song -----------------------------------------------------------------

def use_own_song(p: Project, src: Path, title: str | None = None) -> dict:
    """Make an audio file the project's song: a WAV copy in work/music (the
    original stays where it is), its beat grid, and the sound settings reset
    to play it from the start under the whole edit."""
    from . import music as mu
    src = Path(src)
    st = src.stat()
    h = hashlib.sha1(f"{src.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:10]
    mu.music_dir(p).mkdir(parents=True, exist_ok=True)
    dest = mu.music_dir(p) / f"own-{h}.wav"
    if not dest.exists():
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", "48000",
                            "-c:a", "pcm_s16le", str(dest)], capture_output=True, text=True)
        if r.returncode != 0 or not dest.exists():
            dest.unlink(missing_ok=True)
            raise ValueError("That file has no sound obCINE can read.")
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                "default=nw=1:nk=1", str(dest)], capture_output=True, text=True).stdout.strip() or 0)
    bt = mu.beat_times(dest)
    track = {"id": f"own-{h}", "title": title or src.stem, "artist": "Your song", "bpm": bt["bpm"],
             "file": dest.name, "duration": round(dur, 2), "fitted": False, "own": True}
    mu.save_sound(p, {"track": track, "beats": bt["beats"], "music": True, "music_offset": 0.0,
                      "music_start": 0.0, "music_len": None})
    _set_brief(p, music_source="own", music=True)
    return track


def remove_music(p: Project) -> dict:
    """No music: the edit keeps its clips' own sound. The downloaded file stays
    in work/music so choosing it again is instant."""
    from . import music as mu
    snd = mu.save_sound(p, {"track": None, "beats": [], "music": False, "music_offset": 0.0, "music_start": 0.0,
                            "music_len": None, "default_audio": "auto" if mode_of(p.brief) == "talking" else "original"})
    _set_brief(p, music_source="none", music=False)
    return snd


def _set_brief(p: Project, **kw) -> None:
    b = p.read_json(p.brief_path, {}) or {}
    b.update(kw)
    p.write_json(p.brief_path, b)


def best_start(p: Project, sound: dict, length: float) -> float:
    """Where in the song a social cut of this length should start: at a
    section or phrase start, choosing the window with the most energy (the
    chorus, the drop) that still fits before the song ends. 0 for a song
    shorter than the cut."""
    from . import musicmap
    track = sound.get("track") or {}
    dur = float(track.get("duration") or 0)
    beats = sound.get("beats") or []
    if not beats or dur <= length + 2:
        return 0.0
    try:
        mm = musicmap.for_sound(p, {**sound, "music_offset": 0})
    except Exception:  # noqa: BLE001 - start at the top without a map
        mm = None
    if not mm or not mm.get("energy"):
        return 0.0
    bts, en = mm["beats"], np.asarray(mm["energy"], float)
    phase = int(mm.get("downbeat_phase") or 0)
    cands = {s["i"] for s in mm.get("sections") or []} | set(range(phase, len(bts), 16))
    best, best_i = -1.0, 0
    for i in sorted(cands):
        t0 = bts[i]
        if t0 + length > dur - 0.5:
            continue
        j = i
        while j < len(bts) and bts[j] < t0 + length:
            j += 1
        if j - i < 4:
            continue
        score = float(en[i:j].mean()) - 0.02 * (t0 / max(1.0, dur))  # earlier wins a tie
        if score > best:
            best, best_i = score, i
    # start a beat early so the first hit isn't clipped
    return round(max(0.0, bts[best_i] - 0.02), 3)


# --- cutting without speech --------------------------------------------------------

def no_music_grid(length: float, bpm: float = NO_MUSIC_BPM) -> list[float]:
    period = 60.0 / bpm
    return [round(i * period, 3) for i in range(int((length + 8) / period) + 1)]


def build_cut(p: Project, log=print) -> dict:
    """The cut for a video with no talking: on the song's beat when there is
    one, otherwise at an even pace over the clips' own sound."""
    from . import beatcut
    from . import music as mu
    snd = mu.load_sound(p)
    tgt = float(p.brief.get("target_length_s") or 60)
    if snd.get("track") and snd.get("beats"):
        upd = {"default_audio": "mute", "music": True}
        if p.brief.get("song_start", "auto") == "auto":
            upd["music_offset"] = best_start(p, snd, tgt)
        snd = mu.save_sound(p, upd)
        if upd.get("music_offset"):
            log(f"song starts at {upd['music_offset']:.1f}s (its strongest {int(tgt)}s)")
        return beatcut.build(p, snd, int(snd.get("shot_beats") or 0), log=log)
    # no song: a steady pace with the footage's own sound
    snd = mu.save_sound(p, {"default_audio": "original", "music": False})
    virt = {**snd, "track": None, "beats": no_music_grid(tgt), "music_offset": 0.0, "music_start": 0.0,
            "beat_fx": False}
    return beatcut.build(p, virt, int(snd.get("shot_beats") or 4), log=log)


# --- presentations -----------------------------------------------------------------

def import_slides(p: Project, src: Path, log=print) -> list[dict]:
    """Turn a presentation into one image per slide in the Record studio's
    stills, in order. PDF works everywhere; Keynote, PowerPoint and
    OpenDocument files go through Keynote on a Mac (or LibreOffice) to a PDF
    first."""
    from . import capture
    src = Path(src)
    ext = src.suffix.lower()
    if ext in capture.IMAGE_EXT:
        tmp = Path(tempfile.mkdtemp(prefix="slide-")) / src.name
        shutil.copy(src, tmp)
        return [capture.add_still(p, tmp, src.name)]
    if ext not in SLIDE_EXT:
        raise ValueError("Choose a PDF, Keynote or PowerPoint file, or slide images.")
    with tempfile.TemporaryDirectory(prefix="slides-") as td:
        td = Path(td)
        pdf = src if ext == ".pdf" else _to_pdf(src, td)
        pages = _pdf_pages(pdf, td)
        if not pages:
            raise ValueError(f"No slides could be read from {src.name}.")
        out = []
        stem = capture.safe_name(src.stem, "Slide")[:40]
        for k, f in enumerate(pages, 1):
            out.append(capture.add_still(p, f, f"{stem} {k:02d}.png"))
        log(f"slides: {len(out)} from {src.name}")
        return out


def _to_pdf(src: Path, td: Path) -> Path:
    dst = td / (src.stem + ".pdf")
    if platform.system() == "Darwin" and _keynote_export(src, dst):
        return dst
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if office:
        try:
            subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", str(td), str(src)],
                           capture_output=True, timeout=300)
        except subprocess.TimeoutExpired:
            pass
        if dst.exists():
            return dst
    raise ValueError(f"obCINE couldn't open {src.name}. Open it in Keynote, PowerPoint or Canva, "
                     "choose File › Export › PDF, and pick that PDF instead.")


def _keynote_export(src: Path, dst: Path) -> bool:
    """Keynote opens .key, .pptx and .ppt and exports every slide to a PDF.
    It stays hidden and the original file isn't changed."""
    if not Path("/Applications/Keynote.app").exists():
        return False
    script = f'''
set src to POSIX file "{_as(src)}"
set dst to POSIX file "{_as(dst)}"
tell application "Keynote"
  set d to open src
  export d to dst as PDF with properties {{PDF image quality:Best, all stages:false, skipped slides:false}}
  close d saving no
end tell'''
    try:
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:  # stuck on a dialog (missing fonts…): try the next way
        subprocess.run(["osascript", "-e", 'tell application "Keynote" to close every document saving no'],
                       capture_output=True, timeout=30)
        return False
    return r.returncode == 0 and dst.exists()


def _as(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _pdf_pages(pdf: Path, td: Path, width: int = 1920) -> list[Path]:
    """Every page of a PDF as a PNG about 1920 px wide."""
    helper = _helper()
    if helper:
        try:
            r = subprocess.run([helper, "pdfpages", str(pdf), str(td), str(width)], capture_output=True,
                               text=True, timeout=600)
        except subprocess.TimeoutExpired:
            r = subprocess.CompletedProcess([], 1)
        got = sorted(td.glob("page-*.png"))
        if r.returncode == 0 and got:
            return got
    if platform.system() == "Darwin":  # PDFKit through JavaScript for Automation: no compiler needed
        try:
            subprocess.run(["osascript", "-l", "JavaScript", "-e", JXA_PDF, str(pdf), str(td), str(width)],
                           capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            pass
        got = sorted(td.glob("page-*.png"))
        if got:
            return got
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-scale-to-x", str(width), "-scale-to-y", "-1", str(pdf),
                        str(td / "page")], capture_output=True)
        got = sorted(td.glob("page-*.png"))
        if got:
            return got
    try:
        import fitz  # PyMuPDF, if installed
        doc = fitz.open(str(pdf))
        out = []
        for i, page in enumerate(doc, 1):
            zoom = width / max(1.0, page.rect.width)
            f = td / f"page-{i:03d}.png"
            page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(str(f))
            out.append(f)
        return out
    except ImportError:
        pass
    if shutil.which("sips"):  # last resort: the first page only
        f = td / "page-001.png"
        subprocess.run(["sips", "-s", "format", "png", str(pdf), "--out", str(f)], capture_output=True)
        if f.exists():
            return [f]
    return []


JXA_PDF = r"""
ObjC.import('PDFKit'); ObjC.import('AppKit');
function run(argv) {
  var doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(argv[0]));
  if (!doc || doc.isNil()) return 'cannot read';
  var W = parseInt(argv[2] || '1920', 10), n = doc.pageCount;
  for (var i = 0; i < n; i++) {
    var page = doc.pageAtIndex(i), b = page.boundsForBox(0);
    var img = page.thumbnailOfSizeForBox($.NSMakeSize(W, Math.round(W * b.size.height / b.size.width)), 0);
    var rep = $.NSBitmapImageRep.imageRepWithData(img.TIFFRepresentation);
    var png = rep.representationUsingTypeProperties(4, $());
    var num = ('00' + (i + 1)).slice(-3);
    png.writeToFileAtomically(argv[1] + '/page-' + num + '.png', true);
  }
  return String(n);
}
"""


def _helper() -> str | None:
    try:
        from .analyze import helper_path
        h = helper_path()
        return str(h) if h else None
    except Exception:  # noqa: BLE001
        return None
