"""Vertical motion-graphics reels (Instagram / Shorts, 1080x1920) from a beat-by-beat spec. Opt-in: `gym-sensei reel`.

Timing comes from measured audio: every beat is voiced first, its length and word boundaries are measured, and the
browser timeline is built from those numbers. The renderer seeks a paused GSAP timeline frame by frame, so the
video stays in sync no matter how slowly a frame draws. The music bed and sound effects are synthesised here, so the
creator owns every sound in the export.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from gym_sensei.config import PROJECT_ROOT, get_settings
from gym_sensei.domain.errors import FatalError
from gym_sensei.media import ffmpeg
from gym_sensei.providers import tts

RATE = ffmpeg.AUDIO_RATE
HERE = Path(__file__).resolve().parent
ASSETS = PROJECT_ROOT / "assets" / "reels"
BIG = {"punch", "day", "words", "outro", "cross", "logo"}  # scenes that land with an impact sound


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\wऀ-ॣ०-ॿ]+", text.casefold())


def _cue(word: str | None, words: list[dict], start: float, end: float, fallback: float) -> float:
    if word:
        want = _tokens(word)
        for w in words:
            if want and _tokens(w["text"])[:1] == want[:1]:
                return w["start"]
    return min(end - 0.1, start + fallback)


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        return a if w.getnchannels() == 1 else a.reshape(-1, w.getnchannels()).mean(axis=1)


def _write(path: Path, a: np.ndarray) -> None:
    pcm = (np.clip(a, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def split_narration(audio: Path, texts: list[str], wd: Path) -> list[tuple[float, float]]:
    """Find where each beat starts and ends in one continuous recording (e.g. made in the ElevenLabs web app).

    Candidate cuts are the pauses in the recording; dynamic programming picks the len(texts)-1 pauses whose segment
    lengths best match each line's share of the text, preferring longer pauses. Returns (start, end) per beat.
    """
    wav = wd / "narration.wav"
    ffmpeg.to_wav(audio, wav)
    a = _read(wav)
    total = len(a) / RATE
    hop = int(0.01 * RATE)
    env = np.sqrt(np.convolve(a ** 2, np.ones(hop * 3) / (hop * 3), mode="same"))[::hop]
    thr = max(1e-4, np.percentile(env, 92) * 0.06)
    quiet = env < thr
    gaps, i = [], 0
    while i < len(quiet):  # pauses >= 0.12 s
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * 0.01 >= 0.12 and i > 0 and j < len(quiet):
                gaps.append(((i + j) / 2 * 0.01, (j - i) * 0.01))
            i = j
        else:
            i += 1
    voiced = np.nonzero(~quiet)[0]
    t0, t1 = (voiced[0] * 0.01, voiced[-1] * 0.01 + 0.01) if len(voiced) else (0.0, total)
    n = len(texts)
    if len(gaps) < n - 1:
        raise FatalError(f"The narration has {len(gaps) + 1} spoken parts but the script has {n} lines. Leave a short "
                         "pause between lines (a new paragraph per line in ElevenLabs).", code="narration_split")
    weights = np.array([max(4, len(t)) for t in texts], float)
    expect = weights / weights.sum() * (t1 - t0)
    G = len(gaps)
    INF = 1e18
    cost = np.full((n, G + 1), INF)  # cost[k][g]: beats 0..k placed, beat k ends at gap g (G = recording end)
    back = np.zeros((n, G + 1), int)
    pos = [g[0] for g in gaps] + [t1]
    for g in range(G):
        cost[0][g] = ((pos[g] - t0 - expect[0]) / expect[0]) ** 2 - 0.4 * min(gaps[g][1], 0.8)
    for k in range(1, n):
        for g in range(k, G + 1):
            if k == n - 1 and g != G:
                continue
            seg = pos[g] - np.array(pos[:g])
            c = cost[k - 1][:g] + ((seg - expect[k]) / expect[k]) ** 2
            if g < G:
                c = c - 0.4 * min(gaps[g][1], 0.8)
            j = int(np.argmin(c))
            cost[k][g], back[k][g] = c[j], j
    cuts, g = [], G
    for k in range(n - 1, 0, -1):
        g = back[k][g]
        cuts.append(pos[g])
    cuts = [t0] + cuts[::-1] + [t1]
    return [(max(0.0, cuts[i] - (0.04 if i else 0)), cuts[i + 1]) for i in range(n)]


def voice_from_narration(spec: dict, wd: Path, progress=print) -> tuple[Path, list[dict], float]:
    """Beats timed from the creator's own recording: one natural, continuous performance instead of line by line."""
    audio = Path(spec["narration"])
    if not audio.is_absolute():
        audio = PROJECT_ROOT / audio
    if not audio.is_file():
        raise FatalError(f"Narration file not found: {audio}", code="narration_missing")
    texts = [b.get("roman") or b["say"] for b in spec["beats"]]
    spans = split_narration(audio, texts, wd)
    progress(f"Narration split into {len(spans)} beats")
    src = _read(wd / "narration.wav")
    # rebuild the track beat by beat, adding the beat's "hold" (seconds of music after the line, e.g. to show reps)
    pieces, beats, t = [], [], 0.0
    for i, (beat, (s, e)) in enumerate(zip(spec["beats"], spans)):
        nxt = spans[i + 1][0] if i + 1 < len(spans) else e + 0.9
        clip = src[int(s * RATE): int(nxt * RATE)]
        hold = float(beat.get("hold", 0.0))
        pieces += [clip, np.zeros(int(hold * RATE), np.float32)]
        end = t + len(clip) / RATE + hold
        start, speech_end = t, min(t + (e - s), end - 0.02)  # a line never runs into the next one
        words = beat["say"].split()
        speech = max(0.2, e - s)
        total_chars = sum(len(w) + 1 for w in words)
        ws, acc = [], 0
        for w in words:  # word times spread over the spoken part, in proportion to their length
            ws.append({"text": w.strip(",.!?।"), "start": round(start + speech * acc / total_chars, 3),
                       "end": round(start + speech * (acc + len(w)) / total_chars, 3)})
            acc += len(w) + 1
        b = {**beat, "index": i, "start": round(start, 3), "end": round(end, 3), "speech_end": round(speech_end, 3), "spoken": ws}
        b["cue_t"] = _cue(beat.get("cue"), ws, start, end, 0.25)
        for n, item in enumerate(beat.get("items", [])):
            item["t"] = _cue(item.get("cue"), ws, start, end, 0.1 + n * 0.5) if item.get("cue") else start + 0.05
        for n, item in enumerate(beat.get("words", []) if beat.get("scene") == "words" else []):
            item["t"] = _cue(item.get("cue"), ws, start, end, 0.1 + n * 0.6)
        for side in ("left", "right"):
            if side in beat:
                beat[side]["t"] = _cue(beat[side].get("cue"), ws, start, end, 0.2 if side == "left" else 1.0)
        beats.append(b)
        t = end
    total = t
    out = wd / "voice.wav"
    _write(out, np.concatenate(pieces)[: int(total * RATE)])
    return out, beats, total


def voice(spec: dict, wd: Path, progress=print) -> tuple[Path, list[dict], float]:
    """Voice every beat; return the joined track, beats with absolute times, and the total length."""
    if spec.get("narration"):
        return voice_from_narration(spec, wd, progress)
    if spec.get("tts") == "elevenlabs":
        from .eleven import ElevenLabsTTS

        st = get_settings()
        ev = spec.get("eleven", {})
        engine = ElevenLabsTTS(st.elevenlabs_api_key or "", ev.get("voice_id") or st.elevenlabs_voice_id or "",
                               ev.get("model") or st.elevenlabs_model, stability=ev.get("stability", 0.4),
                               similarity=ev.get("similarity", 0.8), style=ev.get("style", 0.35),
                               speed=ev.get("speed", 1.05))
    else:
        engine = tts.EdgeTTS(spec.get("rate", "+0%"), spec.get("pitch", "+0Hz"))
    gap = float(spec.get("gap", 0.18))
    parts, beats, t = [], [], 0.0

    def synth(i: int) -> list:
        beat = spec["beats"][i]
        raw, wav, idx = wd / f"beat{i:02d}.mp3", wd / f"beat{i:02d}.wav", wd / f"beat{i:02d}.json"
        sig = [beat["say"], spec["voice"], engine.rate, engine.pitch, gap]
        cached = json.loads(idx.read_text(encoding="utf-8")) if idx.is_file() and wav.is_file() else None
        if cached and cached.get("sig") == sig:
            return [tts.Timed(**w) for w in cached["words"]]
        for attempt in range(3):
            try:
                words = engine.synth_sentence(beat["say"], "hi", spec["voice"], raw)
                break
            except Exception:  # noqa: BLE001 - Edge is a network service; retry briefly
                if attempt == 2:
                    raise
                time.sleep(2 + attempt * 3)
        ffmpeg.to_wav(raw, wav, pad_s=gap)
        if ffmpeg.audio_stats(wav)["mean_db"] < -50:
            raise FatalError(f"Beat {i + 1} came back silent from the speech service.", code="tts_silent")
        idx.write_text(json.dumps({"sig": sig, "words": [w.__dict__ for w in words]}, ensure_ascii=False),
                       encoding="utf-8")
        progress(f"Voiced beat {i + 1}/{len(spec['beats'])}")
        return words

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2 if spec.get("tts") == "elevenlabs" else 4) as pool:  # network-bound; the render worker is unaffected
        all_words = list(pool.map(synth, range(len(spec["beats"]))))
    for i, beat in enumerate(spec["beats"]):
        wav, words = wd / f"beat{i:02d}.wav", all_words[i]
        with wave.open(str(wav)) as w:
            dur = w.getnframes() / w.getframerate()
        if dur <= gap + 0.1:
            raise FatalError(f"Beat {i + 1} came back silent from the speech service.", code="tts_silent")
        ws = [{"text": w.text, "start": round(t + w.start, 3), "end": round(t + w.end, 3)} for w in words]
        end = t + dur
        b = {**beat, "index": i, "start": round(t, 3), "end": round(end, 3), "speech_end": round(end - gap, 3),
             "spoken": ws}
        b["cue_t"] = _cue(beat.get("cue"), ws, t, end, 0.25)
        for n, item in enumerate(beat.get("items", [])):
            item["t"] = _cue(item.get("cue"), ws, t, end, 0.1 + n * 0.5) if item.get("cue") else t + 0.05
        for n, item in enumerate(beat.get("words", []) if beat.get("scene") == "words" else []):
            item["t"] = _cue(item.get("cue"), ws, t, end, 0.1 + n * 0.6)
        for side in ("left", "right"):
            if side in beat:
                beat[side]["t"] = _cue(beat[side].get("cue"), ws, t, end, 0.2 if side == "left" else 1.0)
        parts.append(wav)
        beats.append(b)
        t = end
    tail = wd / "tail.wav"
    _write(tail, np.zeros(int(RATE * 0.9), np.float32))
    parts.append(tail)
    out = wd / "voice.wav"
    ffmpeg.concat_wavs(parts, out)
    return out, beats, t + 0.9


def _env(n: int, attack: float, decay: float) -> np.ndarray:
    a = max(1, int(attack * RATE))
    e = np.exp(-np.arange(n) / max(1.0, decay * RATE))
    e[:a] *= np.linspace(0, 1, a)
    return e


def music(beats: list[dict], total: float, voice_track: np.ndarray, bpm: float = 96.0) -> np.ndarray:
    """A dark half-time beat with sidechain ducking under the voice, plus whooshes and impacts on scene changes."""
    rng = np.random.default_rng(7)
    n = int(total * RATE)
    out = np.zeros(n, np.float32)
    step = 60 / bpm / 2  # eighth notes

    def add(sig: np.ndarray, at: float, gain: float) -> None:
        i = int(at * RATE)
        if 0 <= i < n:
            seg = sig[: n - i]
            out[i : i + len(seg)] += gain * seg

    kn = int(0.45 * RATE)
    tk = np.arange(kn) / RATE
    kick = np.sin(2 * np.pi * np.cumsum(45 + 95 * np.exp(-tk * 28)) / RATE) * _env(kn, 0.002, 0.16)
    sn = int(0.25 * RATE)
    noise = rng.standard_normal(sn).astype(np.float32)
    snare = (np.diff(noise, prepend=0) * 0.6 + np.sin(2 * np.pi * 190 * np.arange(sn) / RATE) * 0.5) * _env(sn, 0.001, 0.06)
    hn = int(0.05 * RATE)
    hat = np.diff(rng.standard_normal(hn).astype(np.float32), prepend=0) * _env(hn, 0.0005, 0.012)
    bn = int(step * 2 * RATE)
    roots = [41.2, 41.2, 49.0, 36.7]  # E1 E1 G1 D1
    i, t = 0, 0.6
    while t < total - 0.5:
        bar, pos = divmod(i, 8)
        if pos in (0, 3, 5):
            add(kick, t, 0.55)
        if pos == 4:
            add(snare, t, 0.32)
        add(hat, t, 0.10 if pos % 2 else 0.16)
        if pos in (0, 4):
            f = roots[bar % 4]
            tb = np.arange(bn) / RATE
            bass = np.tanh(2.2 * np.sin(2 * np.pi * f * tb)) * _env(bn, 0.01, 0.35)
            add(bass.astype(np.float32), t, 0.22)
        t += step
        i += 1
    # duck the bed under speech
    win = int(0.05 * RATE)
    v = np.convolve(np.abs(voice_track[:n]), np.ones(win) / win, mode="same") if len(voice_track) else np.zeros(n)
    v = np.pad(v, (0, max(0, n - len(v))))[:n]
    duck = 1 - 0.55 * np.clip(v / 0.04, 0, 1)
    duck = np.convolve(duck, np.ones(win * 4) / (win * 4), mode="same")
    out *= duck.astype(np.float32)
    # transitions
    wn = int(0.35 * RATE)
    whoosh = np.cumsum(rng.standard_normal(wn)).astype(np.float32)
    whoosh = np.diff(whoosh, prepend=0) * np.sin(np.linspace(0, np.pi, wn)) ** 2
    inn = int(0.9 * RATE)
    ti = np.arange(inn) / RATE
    impact = (np.sin(2 * np.pi * np.cumsum(30 + 60 * np.exp(-ti * 9)) / RATE) * _env(inn, 0.001, 0.32)
              + 0.25 * rng.standard_normal(inn) * _env(inn, 0.001, 0.03))
    for b in beats[1:]:
        add(whoosh, b["start"] - 0.22, 0.10)
    for b in beats:
        if b["scene"] in BIG:
            add(impact.astype(np.float32), b["cue_t"] if b["scene"] in {"day", "cross"} else b["start"], 0.45)
    return out


def mix(voice_wav: Path, beats: list[dict], total: float, out: Path) -> None:
    v = _read(voice_wav)
    v = v / max(1e-6, np.abs(v).max()) * 0.89
    n = int(total * RATE)
    v = np.pad(v, (0, max(0, n - len(v))))[:n]
    m = music(beats, total, v)
    _write(out, np.tanh((v + m) * 1.05) * 0.95)


def _srt(beats: list[dict]) -> str:
    def ts(x: float) -> str:
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    # Roman Hinglish when the script has it (what viewers read), else the spoken text; cues never overlap
    out = []
    for i, b in enumerate(beats):
        end = b["speech_end"] if i + 1 == len(beats) else min(b["speech_end"], beats[i + 1]["start"] - 0.001)
        out.append(f"{i + 1}\n{ts(b['start'])} --> {ts(max(end, b['start'] + 0.2))}\n{b.get('roman') or b['say']}\n\n")
    return "".join(out)


def _chrome() -> str:
    from gym_sensei.reels.chrome import chrome_path

    c = chrome_path()
    if not c:
        raise FatalError("Reel export needs Chrome or Edge.", code="reel_renderer_missing")
    return c


def render(spec_path: Path, out_dir: Path, progress=print, preview: list[float] | None = None) -> dict:
    s = get_settings()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("review") and not spec.get("review_accepted"):
        raise FatalError("This reel has unresolved fact-check notes. Edit the beats, then delete \"review\" or set "
                         "\"review_accepted\": true in the spec:\n- " + "\n- ".join(spec["review"]), code="reel_review")
    char = ASSETS / spec["character"]
    if not (char / "hero.png").is_file():
        raise FatalError(f"Character art missing: {char / 'hero.png'}", code="reel_assets")
    node = shutil.which("node")
    gsap = PROJECT_ROOT / "node_modules" / "gsap" / "dist" / "gsap.min.js"
    puppeteer = PROJECT_ROOT / "node_modules" / "puppeteer-core"
    if not (node and gsap.is_file() and puppeteer.is_dir()):
        raise FatalError("Reel export needs Node, GSAP and puppeteer-core (run `npm install` in the project folder).",
                         code="reel_renderer_missing")
    out_dir.mkdir(parents=True, exist_ok=True)
    wd = out_dir / "work"
    wd.mkdir(exist_ok=True)
    t0 = time.time()
    voice_wav, beats, total = voice(spec, wd, progress)
    t_voice = time.time() - t0
    progress(f"Voice: {total:.1f}s measured in {t_voice:.0f}s. Mixing music and sound effects")
    mix(voice_wav, beats, total, wd / "mix.wav")
    fps = int(spec.get("fps", 30))
    gen = pose_meta(char)
    sheets_file = char / "gen" / "sheets.json"
    sheets = json.loads(sheets_file.read_text(encoding="utf-8")) if sheets_file.is_file() else {}
    tile = char / "bg_tile.jpg"  # the scenery repeated with a mirrored copy: scrolls forever without a seam
    if (char / "bg.jpg").is_file() and (not tile.is_file() or tile.stat().st_mtime < (char / "bg.jpg").stat().st_mtime):
        from PIL import Image, ImageOps

        with Image.open(char / "bg.jpg") as bg_im:
            bg_rgb = bg_im.convert("RGB")
            both = Image.new("RGB", (bg_rgb.width * 2, bg_rgb.height))
            both.paste(bg_rgb, (0, 0))
            both.paste(ImageOps.mirror(bg_rgb), (bg_rgb.width, 0))
            both.save(tile, quality=90)
    from .muscles import LABELS, spots

    for b in beats:
        group = b.get("glow")
        if not group or not b.get("actor"):
            continue
        names = [b["actor"]] if isinstance(b["actor"], str) else list(b["actor"])
        for d in sheets.values():  # the renderer plays the interpolated frames of a sheet
            if d.get("dense") and names == d["frames"]:
                names = d["dense"]
        b["glow_spots"] = {n: spots(char / "gen" / f"{n}.png", group) for n in names if (char / "gen" / f"{n}.png").is_file()}
        b.setdefault("muscle", LABELS.get(group, group.upper()))
    timeline = {"gen": gen, "sheets": sheets, "title": spec["title"], "handle": spec.get("handle", ""), "chip": spec.get("chip", ""), "bg": spec.get("bg", "bg.jpg" if (char / "bg.jpg").is_file() else ""),
                "bg_tile": "bg_tile.jpg" if (char / "bg_tile.jpg").is_file() else "",
                "captions": spec.get("captions", True), "duration": round(total, 3), "fps": fps,
                "width": 1080, "height": 1920, "beats": beats,
                "assets": (char.resolve().as_uri() + "/")}
    (wd / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False), encoding="utf-8")
    (wd / "index.html").write_text(
        (HERE / "reel.html").read_text(encoding="utf-8")
        .replace("__GSAP__", gsap.resolve().as_uri())
        .replace("__REEL_JS__", (HERE / "reel.js").resolve().as_uri())
        .replace("__TIMELINE__", json.dumps(timeline, ensure_ascii=False).replace("</", "<\\/")),
        encoding="utf-8")
    config = {"width": 1080, "height": 1920, "fps": fps, "page": (wd / "index.html").resolve().as_uri(),
              "executablePath": _chrome(), "puppeteer": str(puppeteer.resolve()), "ffmpeg": s.tool("ffmpeg"),
              "preset": s.video_preset, "threads": s.ffmpeg_threads or 4,
              # CPU raster is ~9x faster here: headless GPU readback of 1080x1920 frames costs ~1.7 s each
              "gpu": bool(spec.get("gpu", False)),
              "only": preview}
    (wd / "render.json").write_text(json.dumps(config), encoding="utf-8")
    progress(f"Rendering {len(preview) if preview else int(total * fps)} frames at 1080x1920")
    t1 = time.time()
    proc = subprocess.run([node, str(HERE / "reel.cjs")], cwd=wd, capture_output=True, encoding="utf-8",
                          errors="replace", timeout=3600, check=False)
    if proc.returncode:
        raise FatalError("Reel render failed. " + proc.stderr[-800:], code="reel_render")
    t_render = time.time() - t1
    if preview:
        return {"frames": sorted(str(p) for p in wd.glob("frame_*.jpg")), "graphics": _graphics(wd)}
    final = out_dir / "reel.mp4"
    shutil.move(str(wd / "clip.mp4"), final)
    # verify: decode everything, and the streams match the measured audio
    ffmpeg.ffmpeg("-v", "error", "-i", str(final), "-f", "null", "-")
    durs = ffmpeg.stream_durations(final)
    if abs(durs.get("video", 0) - total) > 0.25 or abs(durs.get("audio", 0) - total) > 0.25:
        raise FatalError(f"Export length mismatch: {durs} vs {total:.2f}s", code="reel_verify")
    ffmpeg.ffmpeg("-ss", str(min(total - 0.5, beats[4]["cue_t"] + 0.6)), "-i", str(final), "-frames:v", "1",
                  str(out_dir / "thumbnail.png"))
    (out_dir / "captions.srt").write_text(_srt(beats), encoding="utf-8")
    meta = {"title": spec["title"], "duration_s": round(total, 2), "resolution": "1080x1920", "fps": fps,
            "voice": spec["voice"], "music": "synthesised locally (owned)", "graphics": _graphics(wd),
            "timings_s": {"voice": round(t_voice), "render": round(t_render)}, "streams": durs,
            "caption": spec.get("caption", ""), "publish": spec.get("publish", {}),
            "fact_check": spec.get("fact_check", [])}
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def pose_meta(char: Path) -> dict:
    """Size, foot position and body scale of every generated pose.

    The image tool draws the character at a different size in every picture, so "s" records how large the body is
    drawn relative to the front reference pose and the renderer shows every pose at one body size. Body size is
    measured on the solid black joggers (8x8 blocks, so line-art strokes do not count): leg length (waistband to
    soles) for upright poses, jogger area for lying or folded ones. Frames cut from one movement sheet were drawn
    on one canvas, so they all share the scale measured on the sheet's most upright frame.
    """
    import json as _json

    from PIL import Image

    from .poses import describe

    SHEET_REF = {"walk": (1, "legs"), "squat": (0, "legs"), "jack": (0, "legs"), "pushup": (0, "area"), "wall": (0, "area"),
                 "jack7": (0, "legs"), "walk8": (2, "legs")}
    sheets = _json.loads((char / "gen" / "sheets.json").read_text(encoding="utf-8")) if (char / "gen" / "sheets.json").is_file() else {}
    in_sheet = {f: (name, i) for name, d in sheets.items() for i, f in enumerate(d["frames"] + d.get("dense", []))}
    gen: dict[str, dict] = {}
    for p in sorted((char / "gen").glob("*.png")) if (char / "gen").is_dir() else []:
        if p.stem.endswith(("_raw", "_sheet")):
            continue
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGBA")).astype(np.int16)
        h, w = a.shape[:2]
        al = a[..., 3] > 128
        band = al[-max(4, h // 30):]
        cols = np.nonzero(band)[1]
        black = (((a[..., 3] > 200) & (a[..., :3].max(axis=-1) < 70)) * 255).astype(np.uint8)
        solid = np.asarray(Image.fromarray(black).resize((max(1, w // 8), max(1, h // 8)), Image.BOX)) > 200
        rows = solid.sum(axis=1)
        filled = np.nonzero(al.any(axis=1))[0]
        waist = np.nonzero(rows >= 0.5 * rows.max())[0] if rows.max() else np.array([])
        if p.stem in in_sheet:
            desc = SHEET_SIDE if (sheets[in_sheet[p.stem][0]].get("side")) else ""
        else:
            try:
                desc = describe(char, p.stem)
            except KeyError:
                desc = ""
        gen[p.stem] = {"w": int(w), "h": int(h), "foot": float(cols.mean()) if cols.size else w / 2,
                       "legs": float(filled[-1] - waist[0] * 8) if waist.size and filled.size else 0.0,
                       "pants": float(solid.sum() * 64), "side": "SIDE VIEW" in desc,
                       "upright": h > 1.25 * w and "bottom" not in desc and "floor" not in desc}
        if p.stem in in_sheet:
            gen[p.stem]["sheet"] = in_sheet[p.stem][0]
    front = gen.get("explain") or next((g for g in gen.values() if g["upright"] and not g["side"] and "sheet" not in g), None)

    def scale(g: dict, method: str, side_ref: dict | None) -> float:
        if not front or not front["legs"]:
            return 1.0
        if method == "legs" and g["legs"]:
            return g["legs"] / front["legs"]
        ref = side_ref if (g["side"] and side_ref) else front
        return (g["pants"] / max(1.0, ref["pants"])) ** 0.5 * ref.get("s", 1.0)

    side_ref = None
    for g in gen.values():  # single poses first
        if "sheet" not in g:
            g["s"] = scale(g, "legs" if g["upright"] else "area", None)
    sq = gen.get("squat_0") or gen.get("squat_stand")
    if sq:
        sq_s = sq["legs"] / front["legs"] if front and front["legs"] and sq["legs"] else sq.get("s", 1.0)
        side_ref = {**sq, "s": sq_s}
    for g in gen.values():
        if "sheet" not in g and not g["upright"] and g["side"] and side_ref:
            g["s"] = scale(g, "area", side_ref)
    for name, d in sheets.items():  # one scale per sheet
        idx, method = SHEET_REF.get(name, (0, "legs"))
        ref = gen.get(d["frames"][min(idx, len(d["frames"]) - 1)])
        if not ref:
            continue
        s = scale(ref, method, side_ref)
        for f in d["frames"] + d.get("dense", []):
            if f in gen:
                gen[f]["s"] = s
                gen[f]["loop"] = bool(d.get("loop"))
        for f in d.get("dense", []):
            if f in gen:
                gen[f]["foot"] = float(d["anchor"])
    # Final, anatomy-based calibration against the reference pose's full height (hair to soles):
    #   standing sheets  -> their upright key pose is as tall as the reference
    #   leaning (wall)   -> toes-to-crown length = 97% of standing height
    #   lying (push-up, plank) -> toes-to-crown length = 95% of standing height
    # Leg length and jogger area are fooled by bent, striding or leaning legs; full body length is not.
    if front:
        H = float(front["h"]) / float(front.get("s", 1.0))  # reference height in "s = 1" pixels

        def length(path: Path) -> float:
            with Image.open(path) as im:
                al = np.asarray(im.convert("RGBA"))[..., 3] > 128
            ys, xs = np.nonzero(al)
            if not len(xs):
                return 0.0
            bottom = ys.max()
            toe_x = xs[ys >= bottom - 3].min()  # the toes: left-most point on the floor (figure faces right)
            d = np.hypot(xs - toe_x, ys - bottom)
            return float(d.max())

        def body_h(path: Path) -> float:
            with Image.open(path) as im:
                al = np.asarray(im.convert("RGBA"))[..., 3] > 128
            ys = np.nonzero(al.any(axis=1))[0]
            return float(ys[-1] - ys[0]) if len(ys) else 0.0

        upright_ref = {"jack7": 0, "jack": 0, "squat": 0, "walk8": 2, "walk": 1}
        for name, d in sheets.items():
            frames = [f for f in d["frames"] + d.get("dense", []) if f in gen]
            if not frames:
                continue
            key = char / "gen" / f"{d['frames'][0]}.png"
            if name in upright_ref:
                if d.get("rig") and d.get("dense"):
                    # Articulated rig frames share one canvas; measure the rig's upright passing frame directly
                    mid = d["dense"][len(d["dense"]) // 4]
                    s = body_h(char / "gen" / f"{mid}.png") / H
                else:
                    key = char / "gen" / f"{d['frames'][min(upright_ref[name], len(d['frames']) - 1)]}.png"
                    s = body_h(key) / H
            elif name == "wall":
                s = length(key) / (0.97 * H)
            elif name == "pushup":
                s = length(key) / (0.95 * H)
            else:
                continue
            for f in frames:
                gen[f]["s"] = s
        for nm, g in gen.items():  # single lying poses (e.g. plank)
            if "sheet" not in g and g["w"] > 1.4 * g["h"]:
                g["s"] = length(char / "gen" / f"{nm}.png") / (0.95 * H)
    for g in gen.values():
        g["s"] = round(max(0.25, min(4.0, g.get("s", 1.0))), 4)
    return gen


SHEET_SIDE = "SIDE VIEW"


def _graphics(wd: Path) -> str:
    p = wd / "graphics.txt"
    return p.read_text(encoding="utf-8").strip() if p.is_file() else "unknown"
