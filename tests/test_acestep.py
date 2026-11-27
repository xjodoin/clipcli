import json
from pathlib import Path

import pytest

from clipcli import acestep


def _home(tmp_path: Path) -> Path:
    (tmp_path / "acestep").mkdir()
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").write_text("#!/bin/sh\n")
    return tmp_path


def test_resolve_home_explains_how_to_install_when_missing(tmp_path: Path, monkeypatch) -> None:
    """The checkout is a one-time manual step, so the error has to be the recipe."""
    monkeypatch.delenv("ACESTEP_HOME", raising=False)
    with pytest.raises(acestep.AceStepError, match="git clone"):
        acestep.resolve_home(tmp_path / "nowhere")


def test_resolve_home_reads_the_environment(tmp_path: Path, monkeypatch) -> None:
    home = _home(tmp_path)
    monkeypatch.setenv("ACESTEP_HOME", str(home))
    assert acestep.resolve_home() == home


def test_it_never_runs_in_clipcli_own_interpreter(tmp_path: Path) -> None:
    """ACE-Step pins transformers<4.58 and the Gemma planner needs 5.5+; sharing
    an interpreter is what this whole subprocess dance exists to avoid."""
    home = _home(tmp_path)
    assert acestep._interpreter(home) == str(home / ".venv" / "bin" / "python")

    (home / ".venv" / "bin" / "python").unlink()
    with pytest.raises(acestep.AceStepError, match="uv sync"):
        acestep._interpreter(home)


def test_config_carries_the_underscore_direction_and_stays_instrumental(tmp_path: Path) -> None:
    config = acestep._write_config(tmp_path, query="warm corporate strings", duration=240.0, seed=7, steps=None)
    text = config.read_text()

    assert "instrumental = true" in text
    assert "duration = 240" in text
    assert "seed = 7" in text
    assert "use_random_seed = false" in text
    assert "no vocals" in text
    assert "warm corporate strings" in text


def test_config_asks_for_a_random_seed_when_none_is_pinned(tmp_path: Path) -> None:
    text = acestep._write_config(tmp_path, query="q", duration=60.0, seed=None, steps=4).read_text()
    assert "use_random_seed = true" in text
    assert "inference_steps = 4" in text
    assert not any(line.startswith("seed =") for line in text.splitlines())


def test_the_generated_length_is_the_edit_up_to_the_models_ceiling(tmp_path: Path, monkeypatch) -> None:
    """Composing at the edit's length is the point of this provider — a bed
    looped under a film is what puts its arc in the wrong place."""
    home = _home(tmp_path)
    asked: dict = {}

    def fake_run(python, home_dir, config):
        asked["config"] = Path(config).read_text()
        (tmp_path / "out").mkdir(exist_ok=True)
        (Path(config).parent / "song.wav").write_bytes(b"RIFF")

    monkeypatch.setattr(acestep, "_run", fake_run)
    monkeypatch.setattr(acestep, "_fit_to_edit", lambda raw, out, duration: out)

    acestep.generate_music_acestep("q", tmp_path / "music", duration=385.0, home=home)
    assert "duration = 385" in asked["config"]

    # Past ACE-Step's own ceiling the tail loops rather than failing.
    (tmp_path / "music" / "acestep-raw.wav").unlink()
    acestep.generate_music_acestep("q", tmp_path / "music", duration=900.0, home=home)
    assert "duration = 600" in asked["config"]


def test_provenance_records_that_nothing_needs_attributing(tmp_path: Path, monkeypatch) -> None:
    home = _home(tmp_path)
    monkeypatch.setattr(acestep, "_run", lambda python, home_dir, config: (Path(config).parent / "a.wav").write_bytes(b"RIFF"))
    monkeypatch.setattr(acestep, "_fit_to_edit", lambda raw, out, duration: out)

    asset = acestep.generate_music_acestep("calm strings", tmp_path / "music", duration=90.0, home=home)
    record = json.loads(asset.metadata_path.read_text())

    assert record["model"] == "ACE-Step 1.5"
    assert record["edit_seconds"] == 90.0
    assert "MIT" in asset.candidate.license
    assert asset.candidate.source == "acestep"


def test_a_run_that_writes_no_audio_is_an_error_not_a_silent_bed(tmp_path: Path, monkeypatch) -> None:
    home = _home(tmp_path)
    monkeypatch.setattr(acestep, "_run", lambda python, home_dir, config: None)
    with pytest.raises(acestep.AceStepError, match="no audio"):
        acestep.generate_music_acestep("q", tmp_path / "music", duration=60.0, home=home)


def test_newest_audio_wins(tmp_path: Path) -> None:
    import os

    old, new = tmp_path / "old.wav", tmp_path / "new.flac"
    old.write_bytes(b"a")
    new.write_bytes(b"b")
    os.utime(old, (1, 1))
    (tmp_path / "notes.txt").write_text("ignored")

    assert acestep._newest_audio(tmp_path) == new


def test_the_cli_is_given_absolute_paths(tmp_path: Path, monkeypatch) -> None:
    """ACE-Step runs with `cwd` set to its own checkout, so a relative work
    directory — what a film's build script passes — resolved against the wrong
    root and the CLI died on "Config file not found"."""
    home = _home(tmp_path)
    seen: dict = {}

    def fake_run(python, home_dir, config):
        seen["config"] = Path(config)
        seen["save_dir"] = Path(config).read_text()
        (Path(config).parent / "song.wav").write_bytes(b"RIFF")

    monkeypatch.setattr(acestep, "_run", fake_run)
    monkeypatch.setattr(acestep, "_fit_to_edit", lambda raw, out, duration: out)
    monkeypatch.chdir(tmp_path)

    asset = acestep.generate_music_acestep("q", Path("out/work/music"), duration=60.0, home=home)

    assert seen["config"].is_absolute()
    assert f'save_dir = "{tmp_path}' in seen["save_dir"]
    assert asset.metadata_path.is_absolute()
