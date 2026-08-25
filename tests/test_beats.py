"""Onset detection for beat-synced cuts."""

import shutil
import wave
from pathlib import Path

import pytest

from clipcli.beats import detect_onsets

_SR = 22050


def _write_click_track(path: Path, burst_times: list[float], *, seconds: float = 3.0) -> None:
    """A noise floor with loud bursts: the floor keeps the mix's head-silence
    trim from shifting the timeline, the bursts are the onsets to find."""
    import numpy as np

    rng = np.random.default_rng(0)
    samples = rng.normal(0.0, 0.02, int(_SR * seconds))
    for at in burst_times:
        start = int(at * _SR)
        samples[start : start + int(0.05 * _SR)] += rng.normal(0.0, 0.8, int(0.05 * _SR))
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(_SR)
        handle.writeframes(pcm.tobytes())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_detect_onsets_finds_the_bursts(tmp_path: Path) -> None:
    bursts = [0.5, 1.1, 1.7, 2.3]
    track = tmp_path / "click.wav"
    _write_click_track(track, bursts)

    onsets = detect_onsets(track)

    for expected in bursts:
        assert any(abs(onset - expected) < 0.08 for onset in onsets), (expected, onsets)


def test_detect_onsets_returns_empty_on_failure(tmp_path: Path) -> None:
    assert detect_onsets(tmp_path / "missing.mp3") == []
