"""`gym-sensei` command line.

  gym-sensei setup / doctor                    download FFmpeg (Windows) / check every dependency
  gym-sensei make "topic" [--reel-spec F]      write, check, render and export one reel through the job queue
  gym-sensei reel-review JOB --accept|--spec F answer a reel paused by the fact checker
  gym-sensei reel-script "topic"               only write a beat spec
  gym-sensei reel SPEC [--preview "1.5,4"]     render a spec directly, without a job or fact check
  gym-sensei status|events|resume|cancel|export|accept JOB
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Gym Sensei reel pipeline")
con = Console()


def _logging(verbose: bool) -> None:
    from gym_sensei.config import get_settings
    logging.basicConfig(level=logging.DEBUG if verbose else get_settings().log_level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "anthropic", "alembic", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.command()
def setup() -> None:
    """Download FFmpeg into ./tools (Windows) and install the two Node packages."""
    import subprocess

    from gym_sensei.config import PROJECT_ROOT
    from gym_sensei.setup_assets import setup as run

    run(log=lambda m: con.print(f"[cyan]•[/] {m}"))
    if not (PROJECT_ROOT / "node_modules" / "puppeteer-core").is_dir():
        subprocess.run([shutil.which("npm") or "npm", "ci", "--no-audit", "--no-fund"], cwd=PROJECT_ROOT, check=True)


@app.command()
def doctor() -> None:
    """Check the programs, artwork, LLM and database the reel pipeline needs."""
    from gym_sensei.config import PROJECT_ROOT, get_settings
    from gym_sensei.providers.llm import available_providers, resolve_provider_kinds
    from gym_sensei.reels import ASSETS
    from gym_sensei.reels.chrome import chrome_path
    s = get_settings()
    t = Table("check", "status", "detail")

    def row(name: str, ok: bool, detail: str = "") -> None:
        t.add_row(name, "[green]ok[/]" if ok else "[red]missing[/]", detail)

    for tool in ("ffmpeg", "ffprobe"):
        p = s.tool(tool)
        row(tool, bool(p), p or "run `gym-sensei setup`")
    row("node", bool(shutil.which("node")), shutil.which("node") or "install Node.js")
    for pkg in ("gsap", "puppeteer-core"):
        row(f"node: {pkg}", (PROJECT_ROOT / "node_modules" / pkg).is_dir(), "npm install")
    row("chrome / edge", bool(chrome_path()), chrome_path() or "install Chrome or Edge")
    for name in ("rife", "realesrgan"):
        exe = s.tools_dir / name / f"{name}-ncnn-vulkan.exe"
        row(name, exe.is_file(), "only needed for new movement art")
    for char in sorted(p for p in ASSETS.iterdir() if p.is_dir()):
        row(f"character {char.name}", (char / "hero.png").is_file() and (char / "gen" / "sheets.json").is_file(),
            f"{len(list((char / 'gen').glob('*.png')))} pictures in gen/")
    avail = available_providers(s)
    row("llm: anthropic", "anthropic" in avail, "ANTHROPIC_API_KEY / ant auth login")
    from gym_sensei.providers.llm.cli_llm import find_claude, find_codex
    row("llm: claude_cli (Claude plan, free)", "claude_cli" in avail, find_claude(s.claude_cli_path) or "not found")
    row("llm: codex_cli (ChatGPT plan, free)", "codex_cli" in avail, find_codex(s.codex_cli_path) or "not found")
    row("llm: ollama", "ollama" in avail, s.ollama_base_url)
    try:
        w, c = resolve_provider_kinds()
        row("llm selection", True, f"writer={w} checker={c}")
    except Exception as e:
        row("llm selection", False, str(e))
    row("elevenlabs (optional)", bool(s.elevenlabs_api_key), "only for specs with \"tts\": \"elevenlabs\"")
    row("database", True, s.database_url)
    con.print(t)


@app.command("init-db")
def init_db() -> None:
    """Apply migrations."""
    from gym_sensei.db.session import init_db as run
    run()
    con.print("[green]database ready[/]")


@app.command()
def worker(verbose: bool = False) -> None:
    """Run the background render worker. Run only one on this laptop."""
    _logging(verbose)
    from gym_sensei.worker.runner import Worker
    Worker().run_forever()


def _local_user():
    from gym_sensei import services as svc
    from gym_sensei.db.session import session_scope
    with session_scope() as s:
        return svc.get_or_create_local_user(s)


@app.command()
def make(prompt: str = typer.Argument(..., help='topic, e.g. "How muscles grow"'),
         spec_file: Path = typer.Option(None, "--reel-spec", help="your own beat spec (JSON); else written from the brand guide"),
         narration: Path = typer.Option(None, "--narration", help="your recorded narration (mp3/wav), e.g. from ElevenLabs"),
         seconds: int = typer.Option(60, help="target length"),
         day: int = typer.Option(None, "--day", help="series day number"),
         character: str = typer.Option("gym_sensei"),
         out: Path = typer.Option(Path("output"), "--out", "-o"), verbose: bool = False) -> None:
    """Make one reel end-to-end on this machine with a single worker."""
    _logging(verbose)
    from gym_sensei import services as svc
    from gym_sensei.db.session import init_db as migrate
    from gym_sensei.db.session import session_scope
    from gym_sensei.domain.brief import JobRequest

    migrate()
    u = _local_user()
    from gym_sensei.reels import narration as reel_narration

    spec = json.loads(spec_file.read_text(encoding="utf-8")) if spec_file else None
    if spec:
        spec.pop("narration", None)  # the job references uploaded narration by id, never by a path
    nid = reel_narration.save(u.id, narration) if narration else None
    req = JobRequest(prompt=prompt, reel={"character": character, "spec": spec, "narration_id": nid,  # type: ignore[arg-type]
                                          "seconds": seconds, "day": day})
    with session_scope() as s:
        try:
            job, _ = svc.create_job(s, u, req, uuid.uuid4().hex)
        except svc.ServiceError as e:
            con.print(f"[red]{e.code}[/]: {e.message}")
            raise typer.Exit(2) from e
        job_id = job.id
        con.print(f"job [bold]{job_id}[/] settings: {json.dumps(job.settings, ensure_ascii=False)}")
    _run_until_done(job_id, out)


def _follow(job_id: str) -> str:
    from sqlalchemy import select

    from gym_sensei.db.models import Event, Job
    from gym_sensei.db.session import session_scope
    from gym_sensei.domain.states import TERMINAL, WAITING, JobState
    seq = 0
    colors = {"state": "bold cyan", "progress": "white", "warning": "yellow", "error": "bold red"}
    while True:
        with session_scope() as s:
            evs = s.scalars(select(Event).where(Event.job_id == job_id, Event.seq > seq).order_by(Event.seq)).all()
            rows = [(e.seq, e.type, e.message) for e in evs]
            job = s.get(Job, job_id)
            state, needs, err = job.state, job.needs_input, job.error_message
        for sq, typ, msg in rows:
            seq = sq
            con.print(f"[{colors.get(typ, 'white')}]{typ:>8}[/] {msg}")
        st = JobState(state)
        if st in TERMINAL or st in WAITING:
            if st == JobState.needs_input and (needs or {}).get("code") == "reel_review":
                con.print(f"[yellow]Review needed:[/] {needs.get('message')}")
                for issue in needs.get("issues", []):
                    con.print(f"  - {issue}")
                con.print(f"Accept with: gym-sensei reel-review {job_id} --accept   (or --spec edited.json)")
            elif st == JobState.failed:
                con.print(f"[red]Failed:[/] {err}\nResume with: gym-sensei resume {job_id}")
            return state
        time.sleep(1.0)


@app.command("reel-review")
def reel_review_cmd(job_id: str, accept: bool = typer.Option(False, "--accept", help="accept the checker's notes"),
                    spec: Path = typer.Option(None, "--spec", help="replace the script with this edited beat spec")) -> None:
    """Answer a reel paused for review, then keep running it here (one worker)."""
    from gym_sensei import services as svc
    from gym_sensei.db.models import Job
    from gym_sensei.db.session import session_scope

    u = _local_user()
    with session_scope() as s:
        job = s.get(Job, job_id)
        try:
            svc.reel_review(s, u, job_id, job.active_revision if job else 1, accept=accept,
                            spec=json.loads(spec.read_text(encoding="utf-8")) if spec else None)
        except svc.ServiceError as e:
            con.print(f"[red]{e.code}[/]: {e.message}")
            raise typer.Exit(2) from e
    _run_until_done(job_id)


@app.command("reel-narration")
def reel_narration_cmd(audio: Path) -> None:
    """Store a narration recording for reels and print its id."""
    from gym_sensei.reels import narration as reel_narration

    con.print(reel_narration.save(_local_user().id, audio))


@app.command("reel-script")
def reel_script(topic: str,
                seconds: int = typer.Option(60, help="target length"),
                day: int = typer.Option(None, help="series day (only for the challenge series)"),
                total: int = typer.Option(25, help="series length when --day is given"),
                character: str = typer.Option("gym_sensei"),
                render_now: bool = typer.Option(False, "--render", help="draw missing poses and render right away")) -> None:
    """Write a reel from a topic with the character's brand guide (assets/reels/<character>/brand.md)."""
    import re as _re

    from gym_sensei.reels import ASSETS, render
    from gym_sensei.reels import poses as _poses
    from gym_sensei.reels.writer import write

    char = ASSETS / character
    slug = (f"day{day:02d}-" if day else "") + (_re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:40] or "reel")
    out = char / "scripts" / f"{slug}.json"
    info = write(topic, char, out, seconds=seconds, day=day, total=total, progress=lambda m: con.print(f"[dim]{m}[/dim]"))
    con.print_json(data=info)
    spec = json.loads(out.read_text(encoding="utf-8"))
    for b in spec["beats"]:
        con.print(f"[bold]{b['scene']:>14}[/bold]  {b.get('roman') or b['say']}")
    # paste-ready narration for the ElevenLabs web app: one line per paragraph (the pauses split the recording)
    paste = out.with_suffix(".narration.txt")
    paste.write_text("\n\n".join(b["say"] for b in spec["beats"]) + "\n", encoding="utf-8")
    con.print(f"Narration to record (paste into ElevenLabs): {paste}")
    if spec.get("new_poses"):
        _poses.add_poses(char, spec["new_poses"])
    if info["review"]:
        con.print("[yellow]Paused for review:[/yellow] fix these lines in the spec, then delete \"review\" "
                  "(or set \"review_accepted\": true) and run: gym-sensei reel " + str(out))
        for x in info["review"]:
            con.print(f"  - {x}")
        return
    if render_now:
        if spec.get("new_poses"):
            con.print("[dim]Drawing new poses with the Codex image tool[/dim]")
            _poses.main(char, [p["name"] for p in spec["new_poses"]], progress=lambda m: con.print(f"[dim]{m}[/dim]"))
        result = render(out, Path("output") / "reels" / out.stem, progress=lambda m: con.print(f"[dim]{m}[/dim]"))
        con.print_json(data=result)
        con.print(f"[green]Done:[/green] output/reels/{out.stem}/reel.mp4  (review it; upload stays manual)")
    else:
        con.print(f"Spec ready: {out}\nRender with: gym-sensei reel {out}")


@app.command()
def reel(spec: Path, out: Path = typer.Option(None, "--out", "-o", help="default: output/reels/<spec name>"),
         preview: str = typer.Option("", help="comma-separated seconds: render only these frames as JPEGs")) -> None:
    """Render a vertical motion-graphics reel (1080x1920) from a beat spec, e.g. assets/reels/gym_sensei/day01.json."""
    from gym_sensei.reels import render

    dest = out or Path("output") / "reels" / spec.stem
    times = [float(x) for x in preview.split(",") if x.strip()] or None
    result = render(spec, dest, progress=lambda m: con.print(f"[dim]{m}[/dim]"), preview=times)
    con.print_json(data=result)
    if not times:
        con.print(f"[green]Done:[/green] {dest / 'reel.mp4'}  (review it; upload stays manual)")


@app.command()
def export(job_id: str, dest: Path = typer.Argument(Path("output"))) -> None:
    """Copy the verified bundle (MP4, SRT, thumbnail, metadata, sources, manifest) to a folder."""
    from gym_sensei import services as svc
    from gym_sensei.db.session import session_scope
    from gym_sensei.storage import get_storage
    u = _local_user()
    with session_scope() as s:
        try:
            out = svc.output(s, u, job_id)
        except svc.ServiceError as e:
            con.print(f"[red]{e.message}[/]")
            raise typer.Exit(1) from e
    dest.mkdir(parents=True, exist_ok=True)
    names = {"video": "reel.mp4", "subtitles": "captions.srt", "thumbnail": "thumbnail.png",
             "metadata": "metadata.json", "sources": "sources.md", "manifest": "manifest.json"}
    store = get_storage()
    for kind, f in out["files"].items():
        store.get_to_path(f["storage_key"], dest / names.get(kind, kind))
    con.print(f"[green]Ready for review:[/] {dest.resolve()}")
    for w in out["warnings"]:
        con.print(f"[yellow]warning[/] {w}")
    md = out["metadata"] or {}
    con.print(f"title: {md.get('title')}  duration: {md.get('duration_s', 0):.1f}s\n"
              "Review it, then accept with: gym-sensei accept " + job_id + "  (upload stays manual)")


@app.command()
def status(job_id: str) -> None:
    from gym_sensei import services as svc
    from gym_sensei.db.session import session_scope
    u = _local_user()
    with session_scope() as s:
        con.print_json(json.dumps(svc.snapshot(s, svc.owned_job(s, u, job_id)), ensure_ascii=False, default=str))


@app.command()
def events(job_id: str) -> None:
    """Follow a job's progress until it finishes or waits for input."""
    _follow(job_id)


def _act(fn_name: str, job_id: str, *args) -> None:
    from gym_sensei import services as svc
    from gym_sensei.db.session import session_scope
    u = _local_user()
    with session_scope() as s:
        try:
            job = getattr(svc, fn_name)(s, u, job_id, *args)
            con.print(f"{job_id}: [bold]{job.state}[/]")
        except svc.ServiceError as e:
            con.print(f"[red]{e.code}[/]: {e.message}")
            raise typer.Exit(1) from e


def _rev(job_id: str) -> int:
    from gym_sensei import services as svc
    from gym_sensei.db.session import session_scope
    with session_scope() as s:
        return svc.owned_job(s, _local_user(), job_id).active_revision


@app.command()
def resume(job_id: str, run: bool = True) -> None:
    _act("resume", job_id)
    if run:
        _run_until_done(job_id)


@app.command()
def accept(job_id: str) -> None:
    """Record that you reviewed and accept this exact revision."""
    _act("accept", job_id, _rev(job_id))


@app.command()
def cancel(job_id: str) -> None:
    _act("cancel", job_id)


def _run_until_done(job_id: str, out: Path = Path("output")) -> None:
    from gym_sensei.worker.runner import Worker
    stop = threading.Event()
    th = threading.Thread(target=Worker("local-0").run_forever, kwargs={"stop": stop}, daemon=True)
    th.start()
    state = _follow(job_id)
    stop.set()
    th.join(timeout=30)
    if state != "ready_for_review":
        raise typer.Exit(1)
    export(job_id, out / job_id)


@app.command()
def clean_work() -> None:
    """Delete leftover per-attempt work folders."""
    from gym_sensei.config import get_settings
    shutil.rmtree(get_settings().data_dir / "work", ignore_errors=True)


if __name__ == "__main__":
    app()
