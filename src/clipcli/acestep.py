"""Local music beds from ACE-Step 1.5.

The other two providers each cost something: Lyria bills an API call and puts the
brief through a hosted model, and Freesound's commercially-usable catalogue is
thin enough that a corporate search can come back with a singing bowl. ACE-Step
runs on the machine, is MIT-licensed weights and code, and — the reason it is
here — generates up to ten minutes in one pass. A montage's bed can be composed
at the length of the film instead of a short piece looped under it, which is what
puts an arc in the wrong place.

It does not share clipcli's virtualenv, and cannot: ACE-Step pins
`transformers<4.58` while the Gemma planner needs 5.5+. So it is driven the way
ffmpeg is — as a tool clipcli knows how to call, installed once beside it::

    git clone https://github.com/ace-step/ACE-Step-1.5 ~/.cache/clipcli/acestep
    cd ~/.cache/clipcli/acestep && uv sync --python python3.12
    .venv/bin/python -m acestep.model_downloader     # ~10 GB

Point `ACESTEP_HOME` elsewhere if it lives somewhere else.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import ffmpeg
from .sound import SoundAsset, SoundCandidate

#: Where the checkout is expected unless ACESTEP_HOME says otherwise.
DEFAULT_ACESTEP_HOME = Path.home() / ".cache" / "clipcli" / "acestep"

#: ACE-Step's own ceiling. Longer edits fall back to looping what it can write.
MAX_GENERATED_SECONDS = 600.0

#: Generation is minutes of local compute, not an API round trip.
GENERATE_TIMEOUT = 3600

#: Written into every prompt: what separates an underscore from a track.
UNDERSCORE_DIRECTION = (
    "Instrumental only, no vocals, no lyrics, no spoken word. Sparse and even: "
    "sustained pads and strings, minimal note activity, no prominent melodic hook "
    "and no drum kit. It sits under a spoken voiceover, so no sudden swells, no "
    "drops, and no section that demands attention."
)


class AceStepError(RuntimeError):
    pass


def resolve_home(home: Path | None = None) -> Path:
    """Find the ACE-Step checkout, or say exactly how to make one."""
    candidate = Path(home or os.environ.get("ACESTEP_HOME") or DEFAULT_ACESTEP_HOME).expanduser()
    if (candidate / "acestep").is_dir():
        return candidate
    raise AceStepError(
        f"No ACE-Step 1.5 checkout at {candidate}. Install it once:\n"
        "  git clone https://github.com/ace-step/ACE-Step-1.5 "
        f"{DEFAULT_ACESTEP_HOME}\n"
        f"  cd {DEFAULT_ACESTEP_HOME} && uv sync --python python3.12\n"
        "  .venv/bin/python -m acestep.model_downloader\n"
        "Or set ACESTEP_HOME to an existing checkout."
    )


def _interpreter(home: Path) -> str:
    """ACE-Step's own interpreter — never clipcli's, whose pins conflict."""
    venv = home / ".venv" / "bin" / "python"
    if venv.exists():
        return str(venv)
    raise AceStepError(
        f"No virtualenv at {venv}. Run `uv sync --python python3.12` in {home}."
    )


def generate_music_acestep(
    query: str,
    output_dir: Path,
    *,
    duration: float,
    home: Path | None = None,
    seed: int | None = None,
    steps: int | None = None,
    home_required: bool = True,
) -> SoundAsset:
    """Compose an instrumental bed for `query`, at the length of the edit."""
    home = resolve_home(home)
    python = _interpreter(home)
    # Absolute from here down. The CLI is run with `cwd` set to the ACE-Step
    # checkout, so a caller's relative work directory — which is what a film's
    # build script passes — would be resolved against the wrong root, both for
    # the `-c` config path and for the `save_dir` written inside it.
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = output_dir / "acestep-raw.wav"

    # ACE-Step is asked for the whole edit, so the piece has a real arc instead
    # of a loop seam every ninety seconds. Past its ceiling, the tail loops.
    asked = min(max(10.0, duration), MAX_GENERATED_SECONDS)

    if not raw.exists():
        work = output_dir / "acestep-work"
        work.mkdir(parents=True, exist_ok=True)
        config = _write_config(work, query=query, duration=asked, seed=seed, steps=steps)
        _run(python, home, config)
        produced = _newest_audio(work)
        if produced is None:
            raise AceStepError(
                f"ACE-Step wrote no audio into {work}. Check the log above; a first "
                "run also downloads ~10 GB of weights."
            )
        # Move rather than copy: a full-length bed is tens of megabytes, the work
        # directory is deleted on the next line either way, and a copy doubles the
        # peak disk it needs for no benefit.
        shutil.move(str(produced), str(raw))
        shutil.rmtree(work, ignore_errors=True)

    candidate = SoundCandidate(
        source="acestep",
        id="acestep-v15",
        title="Generated underscore",
        author="ACE-Step 1.5 (local)",
        page_url="https://github.com/ace-step/ACE-Step-1.5",
        preview_url="",
        # MIT weights, generated locally: nothing to attribute and nothing to
        # clear. Recorded anyway, because a film's music always gets asked about.
        license="Generated locally with ACE-Step 1.5 (MIT); no attribution required",
        duration=duration,
        tags=query.split(),
    )
    metadata_path = output_dir / "music.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "ACE-Step 1.5",
                "home": str(home),
                "query": query,
                "prompt_direction": UNDERSCORE_DIRECTION,
                "generated_seconds": asked,
                "edit_seconds": duration,
                "license": candidate.license,
            },
            indent=2,
        )
    )
    return SoundAsset(
        path=_fit_to_edit(raw, output_dir / "music.wav", duration=duration),
        metadata_path=metadata_path,
        candidate=candidate,
    )


def _write_config(work: Path, *, query: str, duration: float, seed: int | None, steps: int | None) -> Path:
    """Write the TOML ACE-Step's CLI reads.

    `-c` is also what keeps it non-interactive: without a config file the CLI
    drops into its setup wizard and waits on stdin forever.
    """
    caption = f"{query.strip().rstrip('.')}. {UNDERSCORE_DIRECTION}"
    lines = [
        f"caption = {json.dumps(caption)}",
        'lyrics = ""',
        "instrumental = true",
        f"duration = {duration:.0f}",
        f"save_dir = {json.dumps(str(work))}",
        'audio_format = "wav"',
        "batch_size = 1",
        # The 5Hz LM drafts the piece before the DiT renders it; worth the time
        # for a bed that has to hold structure over minutes.
        "thinking = true",
        "use_random_seed = false" if seed is not None else "use_random_seed = true",
    ]
    if seed is not None:
        lines.append(f"seed = {seed}")
    if steps is not None:
        lines.append(f"inference_steps = {steps}")
    config = work / "clipcli-acestep.toml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config


def _run(python: str, home: Path, config: Path) -> None:
    process = subprocess.run(
        [python, "cli.py", "-c", str(config)],
        cwd=str(home),
        # MLX for the LM on Apple Silicon; the DiT runs on MPS.
        env={**os.environ, "ACESTEP_LM_BACKEND": os.environ.get("ACESTEP_LM_BACKEND", "mlx")},
        # With the LM stage on, ACE-Step pauses to let a person edit the drafted
        # prompt and waits on a bare `input()`. Answering it with a newline takes
        # the draft unedited, which is what an automated run wants; closed stdin
        # raises EOFError and kills the generation instead.
        input="\n" * 4,
        capture_output=True,
        text=True,
        timeout=GENERATE_TIMEOUT,
    )
    if process.returncode != 0:
        tail = "\n".join((process.stderr or process.stdout or "").splitlines()[-25:])
        raise AceStepError(f"ACE-Step failed (exit {process.returncode}):\n{tail}")
    # Generation is slow enough that silence looks like a hang; show the tail.
    for line in (process.stdout or "").splitlines()[-6:]:
        print(f"[acestep] {line}", file=sys.stderr)


_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"}


def _newest_audio(work: Path) -> Path | None:
    """ACE-Step names its own output; take the newest audio file it left."""
    audio = [path for path in work.rglob("*") if path.suffix.lower() in _AUDIO_SUFFIXES]
    return max(audio, key=lambda path: path.stat().st_mtime) if audio else None


def _fit_to_edit(raw: Path, output: Path, *, duration: float) -> Path:
    """Trim (or, past the model's ceiling, loop) to the edit, with fades."""
    fade_out_at = max(0.0, duration - 2.0)
    ffmpeg.run(
        [
            "ffmpeg", "-y",
            "-stream_loop", "-1",
            "-i", str(raw),
            "-t", f"{max(1.0, duration):.3f}",
            "-af", f"afade=t=in:st=0:d=1.2,afade=t=out:st={fade_out_at:.3f}:d=2.0",
            "-ar", "48000",
            "-ac", "2",
            str(output),
        ],
        timeout=600,
    )
    return output
