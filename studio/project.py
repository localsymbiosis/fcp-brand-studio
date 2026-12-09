"""Project folder layout and state for the staged editing workflow.

A project is one folder:

    <project>/
      raw/            camera + audio originals (never modified)
      references/     reference videos / links for style
      broll/          b-roll library
      deliverables/   finished renders
      work/           everything the app generates (proxies, audio, transcripts,
                      rough cut, storyboard, beat renders); safe to delete
      brief.json      creative direction, survey questions, objectives
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

FOLDERS = ("raw", "references", "broll", "deliverables", "work")
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".mxf", ".avi", ".mkv", ".mts", ".braw", ".webm"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".aif", ".aiff", ".flac"}

DEFAULT_BRIEF = {
    "title": "",
    "creative_direction": "",
    "references": [],
    "template": None,
    "survey_questions": [],
    "objectives": [],
    "rough_cut": {
        "min_silence_s": 0.6,
        "pad_s": 0.12,
        "remove_fillers": True,
        "remove_soft_fillers": False,
    },
}

STAGES = ("ingest", "transcribe", "parse", "rough_cut", "storyboard", "edit",
          "sound", "final")


@dataclass
class Project:
    root: Path

    @classmethod
    def init(cls, root: str | Path) -> "Project":
        root = Path(root).expanduser().resolve()
        for f in FOLDERS:
            (root / f).mkdir(parents=True, exist_ok=True)
        p = cls(root)
        if not p.brief_path.exists():
            p.write_json(p.brief_path, DEFAULT_BRIEF)
        if not p.state_path.exists():
            p.write_json(p.state_path, {s: {"status": "pending"} for s in STAGES})
        return p

    @classmethod
    def open(cls, root: str | Path) -> "Project":
        root = Path(root).expanduser().resolve()
        if not (root / "raw").is_dir():
            raise FileNotFoundError(f"{root} is not a project (no raw/ folder); run init first")
        return cls.init(root)

    # paths -----------------------------------------------------------------
    def dir(self, name: str) -> Path:
        return self.root / name

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def brief_path(self) -> Path:
        return self.root / "brief.json"

    @property
    def state_path(self) -> Path:
        return self.work / "state.json"

    @property
    def media_index_path(self) -> Path:
        return self.work / "media.json"

    @property
    def roughcut_path(self) -> Path:
        return self.work / "roughcut.json"

    def transcript_path(self, media_id: str) -> Path:
        return self.work / "transcripts" / f"{media_id}.json"

    # io --------------------------------------------------------------------
    @staticmethod
    def read_json(path: Path, default=None):
        if not path.exists():
            return default
        return json.loads(path.read_text())

    @staticmethod
    def write_json(path: Path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(path)

    @property
    def brief(self) -> dict:
        b = dict(DEFAULT_BRIEF)
        b.update(self.read_json(self.brief_path, {}) or {})
        rc = dict(DEFAULT_BRIEF["rough_cut"])
        rc.update(b.get("rough_cut") or {})
        b["rough_cut"] = rc
        return b

    def set_stage(self, stage: str, status: str, **extra) -> None:
        state = self.read_json(self.state_path, {}) or {}
        state[stage] = {"status": status, **extra}
        self.write_json(self.state_path, state)

    def stage(self, stage: str) -> dict:
        return (self.read_json(self.state_path, {}) or {}).get(stage, {"status": "pending"})
