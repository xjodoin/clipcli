"""Onset detection for beat-synced cuts.

The music bed is decoded exactly the way the final mix hears it (same
head-silence trim), reduced to an onset-strength envelope by spectral flux,
and peak-picked. numpy already ships with the opencv dependency, so this
costs no new install; on any failure the caller gets an empty list and the
cuts stay where the narration put them.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

_SAMPLE_RATE = 22050
_FRAME = 1024
_HOP = 512

# Must match the head trim mix_voiceover_music applies to the music bed, or
# every onset time would be shifted by the length of the track's lead-in.
_MIX_HEAD_TRIM = "silenceremove=start_periods=1:start_threshold=-45dB"


def detect_onsets(audio: Path, *, min_gap: float = 0.25) -> list[float]:
    """Times (seconds, in mix timeline) of the track's percussive onsets."""
    try:
        return _detect(audio, min_gap=min_gap)
    except Exception:
        return []


def _detect(audio: Path, *, min_gap: float) -> list[float]:
    import numpy as np

    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(audio),
            "-af",
            _MIX_HEAD_TRIM,
            "-ac",
            "1",
            "-ar",
            str(_SAMPLE_RATE),
            "-f",
            "s16le",
            "-",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=600,
    ).stdout
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size < _FRAME * 4:
        return []

    count = 1 + (samples.size - _FRAME) // _HOP
    index = np.arange(_FRAME)[None, :] + _HOP * np.arange(count)[:, None]
    window = np.hanning(_FRAME).astype(np.float32)
    spectra = np.abs(np.fft.rfft(samples[index] * window, axis=1))
    # Spectral flux: energy arriving in the spectrum from one frame to the next.
    envelope = np.clip(np.diff(spectra, axis=0), 0.0, None).sum(axis=1)
    peak = float(envelope.max())
    if peak <= 0.0:
        return []
    envelope /= peak

    # A peak must be a local maximum and clear the ~1s local average by a
    # margin, so a sustained pad doesn't read as one long onset.
    smooth = int(round(_SAMPLE_RATE / _HOP))
    local = np.convolve(envelope, np.ones(smooth) / smooth, mode="same")
    candidates = [
        i
        for i in range(1, len(envelope) - 1)
        if envelope[i] > envelope[i - 1]
        and envelope[i] >= envelope[i + 1]
        and envelope[i] > local[i] * 1.5 + 0.05
    ]

    # Strongest-first pick with a refractory gap keeps the beat, not the noise.
    min_frames = max(1, int(round(min_gap * _SAMPLE_RATE / _HOP)))
    picked: list[int] = []
    for i in sorted(candidates, key=lambda i: float(envelope[i]), reverse=True):
        if all(abs(i - j) >= min_frames for j in picked):
            picked.append(i)
    return sorted((i + 1) * _HOP / _SAMPLE_RATE for i in picked)
