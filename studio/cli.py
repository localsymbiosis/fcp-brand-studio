"""Command line: python -m studio <command> <project folder>

  init      create raw/ references/ broll/ deliverables/ work/ and brief.json
  ingest    probe footage, make proxies + audio, sync external audio
  transcribe  word-timed transcripts (faster-whisper or mlx)
  parse     clips by survey question/objective + rough cut
  review    open the rough-cut player in the browser
  render    rough-cut preview MP4 + FCPXML + EDL
  roughcut  ingest + transcribe + parse + review, in one go
  status    stage status
  app       open the Brand Studio home screen (projects, new-project questions)
"""
from __future__ import annotations

import argparse
import json

from . import ingest as ingest_mod
from . import parse as parse_mod
from . import render as render_mod
from . import transcribe as tr_mod
from .project import Project


def main(argv=None):
    ap = argparse.ArgumentParser(prog="studio", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["init", "ingest", "transcribe", "parse", "review",
                                        "render", "roughcut", "status", "app"])
    ap.add_argument("project", nargs="?", help="project folder (for app: projects library folder)")
    ap.add_argument("--model", default="small", help="whisper model (tiny/base/small/medium/large-v3)")
    ap.add_argument("--backend", default="faster-whisper", choices=list(tr_mod.BACKENDS))
    ap.add_argument("--language", default=None)
    ap.add_argument("--force", action="store_true", help="redo transcription")
    ap.add_argument("--order", choices=["by_question", "chronological"])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)

    if a.command == "app":
        from .app import DEFAULT_LIBRARY, Library, serve_app
        httpd = serve_app(Library(a.project or DEFAULT_LIBRARY), port=a.port,
                          open_browser=not a.no_browser)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return
    if not a.project:
        ap.error("project folder required")
    if a.command == "init":
        p = Project.init(a.project)
        print(f"project ready at {p.root}\n  put footage in raw/, references in references/, "
              f"b-roll in broll/; edit brief.json (survey_questions, objectives)")
        return
    p = Project.open(a.project)
    if a.command in ("ingest", "roughcut"):
        ingest_mod.ingest(p)
    if a.command in ("transcribe", "roughcut"):
        tr_mod.transcribe(p, model=a.model, backend=a.backend, language=a.language, force=a.force)
    if a.command in ("parse", "roughcut"):
        parse_mod.parse(p, order=a.order)
    if a.command == "render":
        render_mod.render_preview(p)
        print(render_mod.export_fcpxml(p))
        print(render_mod.export_edl(p))
    if a.command == "status":
        print(json.dumps(p.read_json(p.state_path, {}), indent=2))
    if a.command in ("review", "roughcut"):
        from .server import serve
        httpd = serve(p, port=a.port, open_browser=not a.no_browser)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
