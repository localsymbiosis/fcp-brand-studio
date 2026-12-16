# Staged editing workflow

## Using the app (no Terminal)

Open **Brand Studio** from the Dock, Spotlight or Applications. Click **New project**, answer
the questions (name, feel, survey questions, goals), pick the footage folder, and
click **Create and start**. When the card says *Ready for review*, click **Review
rough cut**. Projects live in `~/Movies/Brand Studio Projects`. Footage is linked,
never moved or copied.

Install or update on a Mac: `bash mac/install.sh` from a checkout of this repo.

**Four kinds of video.** The first question in New project:

- **Talking head**: transcribed, answers grouped by question, dead air and fillers cut.
- **Music video**: your song plays start to finish without a break and the footage is cut to its beat. Pick 15 s to 2 min; obCINE starts the song at its strongest part (or from the top). No transcription, so it's quick.
- **No talking**: b-roll and process footage cut to music, or with no music at a steady pace with the clips' own sound.
- **Jam**: recordings of you playing. The recording's own sound plays unbroken; obCINE finds its strongest stretches (15 s to 2 min, starting and ending on a phrase) and suggests the best few. In the editor's **Jam** panel you tick the parts to export, add your own, tap the players to keep in frame, and choose the camera: follow them, cut or pan between them every few bars, or show the whole frame. **Export** writes one file per ticked part.
- **Presentation**: pick a PDF, Keynote or PowerPoint file (Keynote opens .pptx; from Canva or Google Slides, download a PDF). Each slide becomes an image in **Record**, where you talk over them on camera and step through with ← →.

**Music is optional.** Choose your own song (an audio file), Epidemic Sound, or none, and change it any time in the editor's Sound panel (**Use my own song…**, **No music**).

**Finishing in Final Cut:** Export writes `deliverables/roughcut.fcpxml`. Import it in Final Cut
(File › Import › XML): the clips come in order with their own frame size and rate, clip sound
muted where obCINE mutes it, and the song on the lane below. Titles, transitions and colour
stay in obCINE's own render.

**Footage moved?** The project card says how many clips can't be found. Click **Find footage**
and pick the folder or drive they moved to; obCINE matches each clip by name and length.

## Under the hood

Footage in, rough cut for approval out. Each stage is locked before the next one
starts, so changes happen at the cheapest level (timing before graphics,
storyboard stills before rendered frames).

| Stage | Command | Output |
|---|---|---|
| 1. Set up | `python -m studio init ~/Movies/MyShoot` | `raw/ references/ broll/ deliverables/ work/ brief.json` |
| 1. Ingest | `python -m studio ingest <project>` | proxies, 16 kHz audio, external-audio sync (clap or any shared sound) |
| 2. Transcribe | `python -m studio transcribe <project> --model small` | word-timed transcripts (`--backend mlx` on Apple Silicon if `mlx-whisper` is installed) |
| 2. Parse | `python -m studio parse <project>` | clips grouped by survey question, tagged by objective, fillers/dead air removed |
| 2. Review | `python -m studio review <project>` | browser player: cut/restore words, trim, reorder, notes, approve |
| 2. Export | `python -m studio render <project>` | preview MP4 + `deliverables/roughcut.fcpxml` (Final Cut / Resolve) + `roughcut.edl` (Premiere / Resolve) |

`python -m studio roughcut <project>` runs ingest → transcribe → parse → review in one go.

## brief.json

```json
{
  "title": "Customer stories — Dec",
  "creative_direction": "Warm, documentary, calm pacing",
  "survey_questions": [
    "What made you choose our product over the alternatives?",
    "How has it changed your daily workflow?"
  ],
  "objectives": [
    {"label": "Price / value", "keywords": ["price", "cost", "value"]},
    {"label": "Time saved", "keywords": ["hours", "time", "save"]}
  ],
  "rough_cut": {"min_silence_s": 0.6, "pad_s": 0.12, "remove_fillers": true, "remove_soft_fillers": false}
}
```

Questions are matched fuzzily against what was actually said, so the interviewer
doesn't have to read them word for word. Question clips are kept but switched off;
each answer runs until the next question. Objectives tag clips by keyword.

## Mac setup

```
brew install ffmpeg
python3 -m pip install faster-whisper numpy   # or: mlx-whisper (faster on Apple Silicon)
```

## Coming next (after rough-cut approval)

3. Storyboard: beats tied to transcript words, still frames per beat
4. Edit: each beat rendered as its own clip (HyperFrames), fresh-agent frame check, notes at timestamp
5. Sound: Epidemic Sound music/SFX via its MCP server, curated SFX shortlist
6. Final render tuned to the machine (VideoToolbox on Apple Silicon), templates and variants (recolours, alternate hooks)
