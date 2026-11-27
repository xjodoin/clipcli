from pathlib import Path

import pytest

from clipcli import ffmpeg, tts


def test_say_tts_builds_commands(monkeypatch, tmp_path: Path) -> None:
    commands = []

    def fake_run(command, timeout=None):
        commands.append(command)

    monkeypatch.setattr(ffmpeg, "run", fake_run)
    monkeypatch.setattr(ffmpeg, "probe_duration", lambda path: 2.5)

    lines = tts.synthesize_voiceover_lines(
        ["Bonjour  le monde.", "Deuxième ligne."],
        tmp_path,
        provider="say",
        voice="Amélie",
    )

    assert len(lines) == 2
    assert lines[0].text == "Bonjour le monde."
    assert lines[0].duration == 2.5
    say_commands = [command for command in commands if command[0] == "say"]
    assert say_commands[0][:3] == ["say", "-o", str(tmp_path / "vo-01.aiff")]
    assert "-v" in say_commands[0] and "Amélie" in say_commands[0]
    convert_commands = [command for command in commands if command[0] == "ffmpeg"]
    assert len(convert_commands) == 2


def test_synthesize_rejects_empty_line(tmp_path: Path) -> None:
    with pytest.raises(tts.VoiceoverError):
        tts.synthesize_voiceover_lines(["   "], tmp_path, provider="say")


def test_write_pcm_wav_roundtrip(tmp_path: Path) -> None:
    import wave

    output = tmp_path / "tone.wav"
    tts._write_pcm_wav(b"\x00\x01" * 2400, output)
    with wave.open(str(output)) as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == 24000
        assert wav.getnframes() == 2400


class _FakeChatterbox:
    sr = 24000

    def __init__(self, takes):
        self.takes = list(takes)
        self.calls = []

    def generate(self, text, **kwargs):
        self.calls.append(kwargs)
        return self.takes.pop(0)


def _take(truncated: bool):
    import torch

    wav = torch.zeros(1, 24000)
    wav[:, :12000] = 0.3  # speech in the first half
    if truncated:
        wav[:, -2000:] = 0.3  # still speaking at the very edge
    return wav


def test_chatterbox_retries_truncated_takes(tmp_path: Path) -> None:
    model = _FakeChatterbox([_take(truncated=True), _take(truncated=False)])

    tts._chatterbox_tts(
        model,
        "Bonjour tout le monde.",
        tmp_path / "vo.wav",
        language="fr-CA",
        reference_audio=None,
        exaggeration=0.6,
    )

    assert len(model.calls) == 2  # retried once, stopped on the clean take
    assert (tmp_path / "vo.wav").exists()


def test_chatterbox_drops_cfg_for_cross_language_default_voice(tmp_path: Path) -> None:
    model = _FakeChatterbox([_take(truncated=False)])

    tts._chatterbox_tts(
        model,
        "Bonjour.",
        tmp_path / "vo.wav",
        language="fr-CA",
        reference_audio=None,
        exaggeration=0.5,
    )

    assert model.calls[0]["language_id"] == "fr"
    assert model.calls[0]["cfg_weight"] == 0.0


def test_chatterbox_keeps_cfg_with_reference_voice(tmp_path: Path) -> None:
    reference = tmp_path / "ref.wav"
    reference.write_bytes(b"RIFF")
    model = _FakeChatterbox([_take(truncated=False)])

    tts._chatterbox_tts(
        model,
        "Bonjour.",
        tmp_path / "vo.wav",
        language="fr-CA",
        reference_audio=str(reference),
        exaggeration=0.5,
    )

    assert model.calls[0]["audio_prompt_path"] == str(reference)
    assert "cfg_weight" not in model.calls[0]


def test_style_ladder_sheds_direction_progressively() -> None:
    from clipcli.tts import _style_ladder

    ladder = _style_ladder(
        "Care continues.",
        "Read as a calm executive narrator. Unhurried, about 150 words per minute.",
    )

    assert len(ladder) == 3
    assert ladder[0].startswith("[Style: Read as a calm executive narrator. Unhurried")
    # Rung two keeps the tone and drops the pacing notes.
    assert ladder[1] == "[Style: Read as a calm executive narrator.]\n\nCare continues."
    assert ladder[2] == "Care continues."
    assert all(rung.endswith("Care continues.") for rung in ladder)


def test_style_ladder_without_direction_is_the_bare_line() -> None:
    from clipcli.tts import _style_ladder

    assert _style_ladder("Care continues.", None) == ["Care continues."]
    assert _style_ladder("Care continues.", "   ") == ["Care continues."]


def test_style_ladder_skips_a_condensed_rung_for_a_one_sentence_style() -> None:
    from clipcli.tts import _style_ladder

    ladder = _style_ladder("Care continues.", "Warm and clinical")

    assert ladder == ["[Style: Warm and clinical.]\n\nCare continues.", "Care continues."]


def test_direction_leak_is_caught_by_length(monkeypatch, tmp_path: Path) -> None:
    from clipcli import tts

    text = "Robert is seventy-one years old. He lives independently at home, and receives home care."
    prompt = tts._styled("Warm, calm, trustworthy narrator for a healthcare story. Measured pace, clear diction", text)
    take = tmp_path / "vo.wav"
    take.write_bytes(b"")
    # Measured on Gemini 3.8 TTS: ~6s bare, ~8s styled cleanly, ~15s with the direction read aloud.
    monkeypatch.setattr(tts.ffmpeg, "probe_duration", lambda path: 15.0)
    assert tts._direction_leaked(take, text, prompt)
    monkeypatch.setattr(tts.ffmpeg, "probe_duration", lambda path: 8.0)
    assert not tts._direction_leaked(take, text, prompt)
    assert not tts._direction_leaked(take, text, text)


def test_rate_limit_detection() -> None:
    from clipcli.tts import _is_rate_limit

    assert _is_rate_limit(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert _is_rate_limit(RuntimeError("quota exceeded for this project"))
    assert not _is_rate_limit(RuntimeError("500 INTERNAL"))
    assert not _is_rate_limit(None)


def test_overrun_ratio_flags_a_repeated_take(monkeypatch, tmp_path: Path) -> None:
    from clipcli import tts

    take = tmp_path / "vo.wav"
    take.write_bytes(b"")
    # 24 words should land near 10.6s; the model said it twice.
    monkeypatch.setattr(tts.ffmpeg, "probe_duration", lambda path: 24.0)
    text = " ".join(["word"] * 24)

    assert tts._overrun_ratio(take, text) > tts.MAX_TAKE_OVERRUN


def test_overrun_ratio_accepts_an_unhurried_read(monkeypatch, tmp_path: Path) -> None:
    from clipcli import tts

    take = tmp_path / "vo.wav"
    take.write_bytes(b"")
    monkeypatch.setattr(tts.ffmpeg, "probe_duration", lambda path: 11.5)

    assert tts._overrun_ratio(take, " ".join(["word"] * 24)) <= tts.MAX_TAKE_OVERRUN


def test_overrun_ratio_skips_very_short_lines(tmp_path: Path) -> None:
    from clipcli import tts

    # "TAKECARE Connect." is legitimately padded with air; the ratio is meaningless.
    assert tts._overrun_ratio(tmp_path / "vo.wav", "TAKECARE Connect.") is None


def test_overrun_ratio_survives_an_unprobeable_take(monkeypatch, tmp_path: Path) -> None:
    from clipcli import tts

    def boom(path):
        raise RuntimeError("not a media file")

    monkeypatch.setattr(tts.ffmpeg, "probe_duration", boom)

    assert tts._overrun_ratio(tmp_path / "vo.wav", " ".join(["word"] * 10)) is None


def test_retime_to_pace_speeds_up_a_slow_take(monkeypatch, tmp_path: Path) -> None:
    from clipcli import tts

    take = tmp_path / "vo.wav"
    take.write_bytes(b"take")
    # 24 words in 10.6s is 136 wpm; 150 wpm wants 9.6s, so tempo ~1.10 —
    # inside the cap, so the exact ratio is what gets applied.
    monkeypatch.setattr(tts.ffmpeg, "probe_duration", lambda path: 10.6)
    commands: list[list[str]] = []

    def fake_run(command, timeout=None):
        commands.append(command)
        Path(command[-1]).write_bytes(b"retimed")

    monkeypatch.setattr(tts.ffmpeg, "run", fake_run)

    tts._retime_to_pace(take, " ".join(["word"] * 24), target_wpm=150)

    filter_arg = commands[0][commands[0].index("-filter:a") + 1]
    assert filter_arg.startswith("atempo=1.10")
    assert float(filter_arg.split("=")[1]) <= tts.MAX_PACE_TEMPO
    # The retimed file replaces the original in place.
    assert take.read_bytes() == b"retimed"


def test_retime_to_pace_caps_the_stretch(monkeypatch, tmp_path: Path) -> None:
    from clipcli import tts

    take = tmp_path / "vo.wav"
    take.write_bytes(b"take")
    # 10 words in 20s is 30 wpm — 150 wpm would need 5x, well past natural.
    monkeypatch.setattr(tts.ffmpeg, "probe_duration", lambda path: 20.0)
    commands: list[list[str]] = []
    monkeypatch.setattr(
        tts.ffmpeg, "run",
        lambda command, timeout=None: (commands.append(command), Path(command[-1]).write_bytes(b"x")),
    )

    tts._retime_to_pace(take, " ".join(["word"] * 10), target_wpm=150)

    filter_arg = commands[0][commands[0].index("-filter:a") + 1]
    assert filter_arg == f"atempo={tts.MAX_PACE_TEMPO:.4f}"


def test_retime_to_pace_leaves_an_on_pace_take_alone(monkeypatch, tmp_path: Path) -> None:
    from clipcli import tts

    take = tmp_path / "vo.wav"
    monkeypatch.setattr(tts.ffmpeg, "probe_duration", lambda path: 9.6)
    monkeypatch.setattr(
        tts.ffmpeg, "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("an on-pace take must not be retimed")),
    )

    tts._retime_to_pace(take, " ".join(["word"] * 24), target_wpm=150)


def test_retime_to_pace_skips_very_short_lines(monkeypatch, tmp_path: Path) -> None:
    from clipcli import tts

    monkeypatch.setattr(
        tts.ffmpeg, "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not retime a two-word line")),
    )

    tts._retime_to_pace(tmp_path / "vo.wav", "TAKECARE Connect.", target_wpm=150)


def test_gemini_tts_steps_down_the_ladder_when_a_take_is_too_slow(tmp_path, monkeypatch) -> None:
    """A long direction makes Gemini read too slowly to retime; the bare line wins."""
    import types as pytypes

    from clipcli import tts

    seen: list[str] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            seen.append(contents)
            return contents  # handed to the fake _inline_audio below

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    fake_genai = pytypes.SimpleNamespace(Client=FakeClient)
    google = pytypes.ModuleType("google")
    google.genai = fake_genai
    from google.genai import types as real_types  # the config classes are real

    fake_genai.types = real_types
    monkeypatch.setitem(__import__("sys").modules, "google", google)
    monkeypatch.setitem(__import__("sys").modules, "google.genai", fake_genai)
    monkeypatch.setattr(tts, "_inline_audio", lambda response: response.encode())
    # Styled prompts come back slow (20s), the bare line at a usable pace (8s).
    monkeypatch.setattr(tts, "_write_pcm_wav", lambda audio, out, **kw: out.write_bytes(audio))
    line = "Robert takes his blood pressure every morning before breakfast at home."
    monkeypatch.setattr(
        tts.ffmpeg, "probe_duration", lambda path: 8.0 if path.read_bytes() == line.encode() else 20.0
    )
    monkeypatch.setattr(tts.time, "sleep", lambda seconds: None)

    out = tmp_path / "vo.wav"
    tts._gemini_tts(
        line, out, voice="Charon", style="Warm narrator. Measured pace, clear diction.",
        model="m", api_key="k", min_wpm=120,
    )

    assert seen[-1] == line  # ended on the bare rung
    assert out.read_bytes() == line.encode()
    assert not list(tmp_path.glob("*-fastest.wav"))


def test_tts_audio_keeps_a_wav_response_as_it_came(tmp_path: Path) -> None:
    """Gemini 3.8 TTS returns a whole WAV; wrapping it again made a click per take."""
    import io
    import wave

    from clipcli.tts import _write_tts_audio

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\x00\x00" * 2400)
    data = buffer.getvalue() + b"C2PA provenance chunk"

    out = tmp_path / "wav.wav"
    _write_tts_audio((data, "audio/wav"), out)
    assert out.read_bytes() == data

    raw = tmp_path / "raw.wav"
    _write_tts_audio((b"\x00\x00" * 4800, "audio/l16; rate=48000; channels=1"), raw)
    with wave.open(str(raw)) as wav:
        assert wav.getframerate() == 48000 and wav.getnframes() == 4800
