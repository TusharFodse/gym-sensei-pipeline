# Gym Sensei reel pipeline

Turns a topic, or your own beat spec, into a 1080x1920 reel you review before posting. Nothing is uploaded.

    reel_script -> reel_check -> reel_assets -> reel_render -> verify_output

## Setup (Windows)

    uv venv --python 3.12
    uv pip install -e ".[dev]"
    .venv\Scripts\gym-sensei.exe setup      # FFmpeg and Node packages
    .venv\Scripts\gym-sensei.exe doctor

Also needed: Node.js, Chrome or Edge, and the Claude or Codex CLI signed in. Copy `.env.example` to `.env`.

## Use

    gym-sensei make "How muscles grow" --day 2
    gym-sensei make "Day 1" --reel-spec assets/reels/gym_sensei/day01.json --narration my_voice.mp3
    gym-sensei reel-review JOB --accept            # or --spec edited.json (checked again)
    gym-sensei reel assets/reels/gym_sensei/day01.json --preview "1.5,4"

`reel` renders directly, without a job or a new fact check.

## Rules

- Run one render at a time on this laptop, counting AI Teacher Studio too: neither project sees the other's worker.
- Specs must use 30 fps, or set `ATS_FPS` to match.
- Reel writing and ElevenLabs calls are not covered by `ATS_BUDGET_USD_PER_JOB`. Stay on a subscription CLI and Edge voices to spend nothing.
- `assets/reels/gym_sensei/gen/` is irreplaceable artwork. Commit it or back it up.
- New poses need the Codex CLI; new movement sheets need `tools/rife` and `tools/realesrgan`.

## Tests

    .venv\Scripts\python.exe -m pytest
