"""Find footage after it moved.

A project links its footage (Mac shortcuts in raw/ and broll/), it never copies
it. When the originals move to another folder or drive, those links break.
`missing` lists what can't be found; `relink` looks in a folder the person
picks and points each broken link at the file with the same name and length.
Original files are only ever read, never moved, renamed or deleted.
"""
from __future__ import annotations

import os
from pathlib import Path

from .project import Project

DUR_TOL = 0.25  # seconds: same file if the length matches this closely


def _found(project: Project, m: dict) -> bool:
    return (project.root / m["path"]).exists()  # follows the link


def missing(project: Project) -> list[dict]:
    """Media the project uses that can't be opened any more."""
    media = project.read_json(project.media_index_path, []) or []
    return [m for m in media if not _found(project, m)]


def _duration(path: Path) -> float | None:
    from .ingest import probe
    try:
        return float(probe(path).get("duration") or 0) or None
    except Exception:  # noqa: BLE001 - an unreadable file is just not a match
        return None


def relink(project: Project, folder: str | Path, max_files: int = 50000) -> dict:
    """Point every missing clip at its file in `folder` (searched with its subfolders).
    A file matches when the name is the same and, if the length is known, the
    length too. Returns {"found": n, "missing": [names still missing]}."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise ValueError("That folder can't be opened.")
    lost = missing(project)
    if not lost:
        return {"found": 0, "missing": []}
    want = {}
    for m in lost:
        want.setdefault(Path(m["path"]).name.lower(), []).append(m)
    cands: dict[str, list[Path]] = {}
    seen = 0
    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            seen += 1
            if f.lower() in want:
                cands.setdefault(f.lower(), []).append(Path(r) / f)
        if seen > max_files:
            break
    found, still = 0, []
    for name, items in want.items():
        for m in items:
            dur = float(m.get("duration") or 0)
            pick = None
            for c in cands.get(name, []):
                if not dur or (d := _duration(c)) is not None and abs(d - dur) <= DUR_TOL:
                    pick = c
                    break
            if not pick:
                still.append(Path(m["path"]).name)
                continue
            link = project.root / m["path"]
            if link.is_symlink():
                link.unlink()
            elif link.exists():  # a real file in the project: never replace it
                still.append(Path(m["path"]).name)
                continue
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(pick.resolve())
            found += 1
    return {"found": found, "missing": sorted(still)}
