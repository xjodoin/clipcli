from __future__ import annotations

import os
import re
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import ffmpeg

DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
DEFAULT_TTS_VOICE = "Charon"

# Roughly 145 words per minute — the pace an unhurried corporate narrator keeps.
WORDS_PER_SECOND = 2.4
# Past this multiple of the expected length, a take is repeating itself or
# reading its own direction rather than merely being slow.
MAX_TAKE_OVERRUN = 1.7

VoiceoverProvider = Literal["chatterbox", "gemini", "say"]


class VoiceoverError(RuntimeError):
    pass


@dataclass(frozen=True)
class VoiceoverLine:
    text: str
    path: Path
    duration: float


def synthesize_voiceover_lines(
    lines: list[str],
    output_dir: Path,
    *,
    provider: VoiceoverProvider = "gemini",
    voice: str | None = None,
    style: str | None = None,
    language: str | None = None,
    exaggeration: float = 0.5,
    model: str = DEFAULT_TTS_MODEL,
    api_key: str | None = None,
    pace_wpm: float | None = None,
) -> list[VoiceoverLine]:
    """Synthesize one WAV file per voiceover line and return measured durations.

    `pace_wpm` retimes each take toward a target words-per-minute. TTS providers
    give no rate control, and a narrator that drifts to 100 wpm stretches every
    scene it narrates, so a montage written for 75 seconds lands at two minutes.
    Retiming is capped (see `_retime_to_pace`) so a slow take is tightened, never
    chipmunked.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    chatterbox = _load_chatterbox(language) if provider == "chatterbox" else None
    results: list[VoiceoverLine] = []
    for index, text in enumerate(lines, start=1):
        output = output_dir / f"vo-{index:02d}.wav"
        cleaned = " ".join(text.split())
        if not cleaned:
            raise VoiceoverError(f"Voiceover line {index} is empty.")
        # Reuse a previously synthesized take when the line is unchanged, so
        # re-renders (e.g. swapping a scene asset) don't re-bill every TTS call.
        cache_key = output.with_suffix(".txt")
        signature = f"{provider}|{voice}|{style}|{language}|{model}|{exaggeration}|{pace_wpm}|ladder3-wav|{cleaned}"
        if output.exists() and cache_key.exists() and cache_key.read_text() == signature:
            results.append(VoiceoverLine(text=cleaned, path=output, duration=ffmpeg.probe_duration(output)))
            continue
        if provider == "chatterbox":
            _chatterbox_tts(
                chatterbox,
                cleaned,
                output,
                language=language,
                reference_audio=voice,
                exaggeration=exaggeration,
            )
        elif provider == "gemini":
            _gemini_tts(
                cleaned,
                output,
                voice=voice or DEFAULT_TTS_VOICE,
                style=style,
                model=model,
                api_key=api_key,
                # Slower than this, the capped retime can't bring the read to pace.
                min_wpm=pace_wpm / MAX_PACE_TEMPO * 0.95 if pace_wpm else None,
            )
        elif provider == "say":
            _say_tts(cleaned, output, voice=voice)
        else:
            raise VoiceoverError(f"Unsupported voiceover provider: {provider}")
        if pace_wpm:
            _retime_to_pace(output, cleaned, target_wpm=pace_wpm)
        cache_key.write_text(signature)
        results.append(VoiceoverLine(text=cleaned, path=output, duration=ffmpeg.probe_duration(output)))
    return results


def _load_chatterbox(language: str | None):
    """Load Chatterbox (Resemble AI, MIT) from Hugging Face.

    The multilingual checkpoint covers French and 20+ other languages and exposes
    emotion exaggeration control, which suits marketing voiceover.
    """
    try:
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    except ImportError as exc:
        raise VoiceoverError(
            "Chatterbox is not installed. Install it with: pip install -e '.[tts]' "
            "(or pip install chatterbox-tts)."
        ) from exc

    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    try:
        return ChatterboxMultilingualTTS.from_pretrained(device=device)
    except Exception:
        if device == "cpu":
            raise
        return ChatterboxMultilingualTTS.from_pretrained(device="cpu")


def _chatterbox_tts(
    model,
    text: str,
    output: Path,
    *,
    language: str | None,
    reference_audio: str | None,
    exaggeration: float,
    attempts: int = 3,
) -> Path:
    import torchaudio

    language_id = (language or "en").split("-")[0].lower()
    kwargs: dict = {
        "language_id": language_id,
        "exaggeration": min(2.0, max(0.0, exaggeration)),
    }
    if reference_audio:
        reference = Path(reference_audio).expanduser()
        if not reference.exists():
            raise VoiceoverError(
                f"Chatterbox voice must be a reference audio file; not found: {reference}"
            )
        kwargs["audio_prompt_path"] = str(reference)
    elif language_id != "en":
        # The built-in voice is an English speaker; per the Chatterbox docs, drop CFG
        # for cross-language generation so the output doesn't keep an English accent.
        kwargs["cfg_weight"] = 0.0

    # The sampler occasionally forces EOS mid-word; keep the take whose ending is
    # quietest and retry the ones that are still speaking at the very edge.
    best_wav = None
    best_tail = None
    for _attempt in range(max(1, attempts)):
        wav = model.generate(text, **kwargs)
        tail = _tail_level(wav, model.sr)
        if best_tail is None or tail < best_tail:
            best_wav, best_tail = wav, tail
        if tail < 0.02:
            break
    output.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output), best_wav.cpu(), model.sr)
    return output


def _tail_level(wav, sample_rate: int, *, window_seconds: float = 0.25) -> float:
    """RMS of the last fraction of a take; loud tails mean the speech was cut off."""
    samples = wav.reshape(-1)
    window = max(1, int(sample_rate * window_seconds))
    tail = samples[-window:].float()
    return float((tail * tail).mean().sqrt())


def _gemini_tts(
    text: str,
    output: Path,
    *,
    voice: str,
    style: str | None,
    model: str,
    api_key: str | None,
    attempts: int = 5,
    min_wpm: float | None = None,
) -> Path:
    """One Gemini take of one line.

    `min_wpm` is the slowest read that pace retiming can still rescue. Gemini 3.x
    TTS slows right down under a long prose direction (a 36-word line went from
    170 wpm bare to 94 wpm with a two-sentence style), and retiming is capped, so
    a take below the floor steps down the style ladder like a failed one would.
    The fastest take is kept if every rung is slow.
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise VoiceoverError("google-genai is not installed.") from exc

    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise VoiceoverError("Set GEMINI_API_KEY or GOOGLE_API_KEY to use Gemini voiceover.")

    client = genai.Client(api_key=api_key)
    # Style steering differs by model generation: 2.5 accepts a prose direction
    # prefixed to the line, while 3.x TTS rejects a long one by returning no
    # candidates at all (and does not accept a system instruction). Rather than
    # branch on model names, try the full direction, then a condensed one, then
    # the bare line — each is a valid read, just with less steering.
    prompts = _style_ladder(text, style)
    config = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    )
    last_error: Exception | None = None
    best: tuple[float, Path] | None = None
    for attempt in range(attempts):
        # Shed style as attempts go on, so a direction the model won't take
        # doesn't cost the whole line.
        contents = prompts[min(attempt, len(prompts) - 1)]
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            audio = _inline_audio(response)
            if audio:
                _write_tts_audio(audio, output)
                overrun = _overrun_ratio(output, text)
                if overrun is None or overrun <= MAX_TAKE_OVERRUN or attempt == attempts - 1:
                    if overrun is not None and overrun > MAX_TAKE_OVERRUN:
                        print(
                            f"[tts] Take runs {overrun:.1f}x the expected length after "
                            f"{attempts} attempts; using it anyway: {text[:50]!r}",
                            file=sys.stderr,
                        )
                    wpm = _take_wpm(output, text)
                    rung = min(attempt, len(prompts) - 1)
                    leaked = _direction_leaked(output, text, contents)
                    if leaked:
                        # Rank a leaked take below any clean one, however slow.
                        wpm = min(wpm or 0.0, 1.0)
                    if leaked or (min_wpm and wpm is not None and wpm < min_wpm):
                        if best is None or wpm > best[0]:
                            best_path = output.with_name(f"{output.stem}-fastest.wav")
                            output.replace(best_path)
                            best = (wpm, best_path)
                        if rung < len(prompts) - 1 and attempt < attempts - 1:
                            reason = (
                                "seems to read the style direction aloud"
                                if leaked
                                else f"read at {wpm:.0f} wpm, too slow to retime to pace"
                            )
                            print(
                                f"[tts] Take {reason}; retrying with less style direction: "
                                f"{text[:50]!r}",
                                file=sys.stderr,
                            )
                            continue  # the next attempt takes the next rung, no back-off
                        best[1].replace(output)
                        return output
                    if best is not None:
                        if wpm is not None and wpm < best[0]:
                            best[1].replace(output)
                        else:
                            best[1].unlink(missing_ok=True)
                    return output
                # Far too long for the words in it: the model either repeated the
                # line or read the style direction aloud. Both are unusable, and
                # both go away on a retry with less direction.
                last_error = VoiceoverError(
                    f"Gemini TTS take ran {overrun:.1f}x the expected length."
                )
            else:
                last_error = VoiceoverError("Gemini TTS returned no audio data.")
        except Exception as exc:  # provider/network errors are retryable
            last_error = exc
        # A montage synthesizes every line back to back, which walks straight into
        # the per-minute TTS quota. Rate limits need a real cool-off, not the
        # couple of seconds that suffices for a blip.
        if attempt == attempts - 1:
            break  # no point sleeping before giving up
        throttled = _is_rate_limit(last_error)
        base = 8.0 if throttled else 1.5
        time.sleep(min(60.0, base * (2**attempt if throttled else attempt + 1)))
    raise VoiceoverError(
        f"Gemini TTS failed for line: {text[:60]!r} ({last_error})"
    ) from last_error


# How far a take may be retimed before the ear hears the speed-up rather than a
# brisker read. Past about 1.15x the narration audibly lurches, which is worse
# than a montage that runs a little long.
MIN_PACE_TEMPO = 0.9
MAX_PACE_TEMPO = 1.15


def _retime_to_pace(take: Path, text: str, *, target_wpm: float) -> Path:
    """Nudge a take toward `target_wpm` with ffmpeg's pitch-preserving atempo."""
    words = len(text.split())
    if words < 3:
        return take
    try:
        actual = ffmpeg.probe_duration(take)
    except Exception:
        return take
    if actual <= 0:
        return take
    wanted = words / (target_wpm / 60.0)
    if wanted <= 0:
        return take
    tempo = min(MAX_PACE_TEMPO, max(MIN_PACE_TEMPO, actual / wanted))
    if abs(tempo - 1.0) < 0.04:
        return take
    retimed = take.with_name(f"{take.stem}-paced.wav")
    ffmpeg.run(
        ["ffmpeg", "-y", "-i", str(take), "-filter:a", f"atempo={tempo:.4f}", str(retimed)],
        timeout=300,
    )
    retimed.replace(take)
    return take


def _take_wpm(take: Path, text: str) -> float | None:
    words = len(text.split())
    if words < 6:
        return None  # too short for a rate to mean anything
    try:
        seconds = ffmpeg.probe_duration(take)
    except Exception:
        return None
    return words / seconds * 60.0 if seconds > 0 else None


def _overrun_ratio(take: Path, text: str) -> float | None:
    """How many times longer the take is than the words in it justify.

    Gemini TTS occasionally repeats a line, or speaks the style direction out
    loud; either way the take runs far past what the script needs. Duration is
    the cheap signal for both, and clipcli times scenes off that duration, so a
    bad take would silently stretch the edit as well as sound wrong.
    """
    words = len(text.split())
    if words < 3:
        return None
    try:
        actual = ffmpeg.probe_duration(take)
    except Exception:
        return None
    expected = words / WORDS_PER_SECOND + 0.6  # + a beat of natural head/tail air
    return actual / expected if expected > 0 else None


def _style_ladder(text: str, style: str | None) -> list[str]:
    """Progressively less-steered renditions of one line, most-styled first.

    The direction rides in a bracketed tag on its own line, never as prose run
    into the script. Written as "Warm narrator, measured pace: <line>", Gemini
    3.8 TTS read the direction aloud on 14 of 24 takes of one film; as
    "[Style: ...]" and a blank line it was never spoken in testing.
    """
    if not style or not style.strip():
        return [text]
    direction = " ".join(style.split()).rstrip(":.")
    ladder = [_styled(direction, text)]
    # First sentence only — usually the tone, minus the pacing and don't-dos.
    condensed = direction.split(". ")[0].strip()
    if condensed and condensed != direction:
        ladder.append(_styled(condensed, text))
    ladder.append(text)
    return ladder


def _styled(direction: str, text: str) -> str:
    return f"[Style: {direction}.]\n\n{text}"


def _direction_leaked(take: Path, text: str, prompt: str) -> bool:
    """Did the take read the style direction aloud?

    Transcription can't be trusted to say: speech models tend to drop a spoken
    "warm, calm narrator..." preamble as if it were an instruction to them. Length
    can — a leaked take runs about as long as direction plus line would.
    """
    if prompt == text:
        return False
    direction_words = len(prompt.split()) - len(text.split())
    if direction_words < 4:
        return False
    try:
        actual = ffmpeg.probe_duration(take)
    except Exception:
        return False
    line_only = len(text.split()) / WORDS_PER_SECOND + 0.6
    return actual > line_only + 0.6 * direction_words / WORDS_PER_SECOND + 1.0


def _is_rate_limit(error: Exception | None) -> bool:
    if error is None:
        return False
    status = getattr(error, "code", None) or getattr(error, "status_code", None)
    if status == 429:
        return True
    text = str(error).lower()
    return "429" in text or "resource_exhausted" in text or "quota" in text or "rate limit" in text


def _inline_audio(response: object) -> tuple[bytes, str] | None:
    """The first audio part of a response, with its mime type."""
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None)
            if data:
                return data, str(getattr(inline, "mime_type", "") or "")
    return None


def _write_tts_audio(audio: tuple[bytes, str] | bytes, output: Path) -> None:
    """Write a TTS response as a WAV, whatever container it came in.

    Gemini 3.1 TTS answers with raw PCM (``audio/l16; rate=24000``), which needs
    a header. Gemini 3.8 TTS answers with a complete WAV that carries a C2PA
    provenance chunk ("Created by Google Generative AI", SynthID). Wrapping that
    file in a second header turned its own header into a click at the start of
    every take and the provenance chunk into a burst of noise at the end. A WAV
    is written as it came, which also keeps its provenance.
    """
    data, mime = audio if isinstance(audio, tuple) else (audio, "")
    output.parent.mkdir(parents=True, exist_ok=True)
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        output.write_bytes(data)
        return
    rate = 24000
    match = re.search(r"rate=(\d+)", mime)
    if match:
        rate = int(match.group(1))
    _write_pcm_wav(data, output, sample_rate=rate)


def _write_pcm_wav(data: bytes, output: Path, *, sample_rate: int = 24000) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(data)


def _say_tts(text: str, output: Path, *, voice: str | None) -> Path:
    aiff = output.with_suffix(".aiff")
    command = ["say", "-o", str(aiff)]
    if voice:
        command.extend(["-v", voice])
    command.append(text)
    ffmpeg.run(command, timeout=300)
    ffmpeg.run(
        ["ffmpeg", "-y", "-i", str(aiff), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(output)],
        timeout=300,
    )
    aiff.unlink(missing_ok=True)
    return output
