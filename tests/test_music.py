"""Lyria 3.5 music beds through the Gemini API."""

import json
import sys
import types as pytypes
from pathlib import Path

import pytest

from clipcli import music
from clipcli.music import MusicError, generate_music


def _install_fake_genai(monkeypatch, *, parts, captured):
    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["modalities"] = config.kwargs.get("response_modalities")
            content = pytypes.SimpleNamespace(parts=parts)
            return pytypes.SimpleNamespace(
                candidates=[pytypes.SimpleNamespace(content=content)]
            )

    class FakeClient:
        def __init__(self, api_key=None):
            captured["api_key"] = api_key
            self.models = FakeModels()

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    genai = pytypes.ModuleType("google.genai")
    genai.Client = FakeClient
    types_mod = pytypes.ModuleType("google.genai.types")
    types_mod.GenerateContentConfig = FakeConfig
    genai.types = types_mod
    google = pytypes.ModuleType("google")
    google.genai = genai

    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)


def _audio_part(data=b"MP3DATA", mime="audio/mpeg"):
    return pytypes.SimpleNamespace(
        inline_data=pytypes.SimpleNamespace(mime_type=mime, data=data), text=None
    )


def _text_part():
    return pytypes.SimpleNamespace(inline_data=None, text="here you go")


def test_generate_music_requests_audio_and_fits_the_edit(monkeypatch, tmp_path: Path) -> None:
    captured: dict = {}
    # Lyria answers with a text part before the audio part; both must be handled.
    _install_fake_genai(monkeypatch, parts=[_text_part(), _audio_part()], captured=captured)
    commands: list[list[str]] = []
    monkeypatch.setattr(music.ffmpeg, "run", lambda command, timeout=None: commands.append(command))

    asset = generate_music("calm corporate piano", tmp_path, duration=42.0, api_key="key")

    assert captured["model"] == "lyria-3.5"
    assert captured["modalities"] == ["AUDIO"]
    assert "42-second" in captured["contents"]
    assert "calm corporate piano." in captured["contents"]
    assert "no vocals" in captured["contents"]
    assert next(tmp_path.glob("lyria-*.mp3")).read_bytes() == b"MP3DATA"
    assert asset.path == tmp_path / "music.wav"
    assert asset.candidate.license == "Generated with lyria-3.5"
    assert asset.candidate.source == "lyria"
    assert asset.metadata_path.exists()

    command = commands[0]
    # Looped and trimmed to the edit, with a fade at each end.
    assert command[command.index("-stream_loop") + 1] == "-1"
    assert command[command.index("-t") + 1] == "42.000"
    assert "afade=t=out:st=40.000" in command[command.index("-af") + 1]


def test_generate_music_reuses_a_cached_track(monkeypatch, tmp_path: Path) -> None:
    _install_fake_genai(monkeypatch, parts=[_audio_part()], captured={})
    monkeypatch.setattr(music.ffmpeg, "run", lambda command, timeout=None: None)
    generate_music("calm", tmp_path, duration=10.0, api_key="key")

    def forbid(*args, **kwargs):
        raise AssertionError("a matching cached track must not regenerate")

    monkeypatch.setattr(music, "_inline_audio", forbid)
    asset = generate_music("calm", tmp_path, duration=10.0, api_key="key")
    assert asset.path == tmp_path / "music.wav"


@pytest.mark.parametrize("changed", [
    {"query": "acoustic guitar"},
    {"model": "another-model"},
    {"duration": 25.0},
])
def test_music_cache_tracks_generation_inputs(monkeypatch, tmp_path, changed):
    captured = {}
    _install_fake_genai(monkeypatch, parts=[_audio_part(b"FIRST")], captured=captured)
    monkeypatch.setattr(music.ffmpeg, "run", lambda command, timeout=None: None)
    kwargs = dict(query="calm", model="lyria-3.5", duration=10.0)
    generate_music(output_dir=tmp_path, api_key="key", **kwargs)
    first = json.loads((tmp_path / "music.json").read_text())

    _install_fake_genai(monkeypatch, parts=[_audio_part(b"SECOND")], captured=captured)
    kwargs.update(changed)
    generate_music(output_dir=tmp_path, api_key="key", **kwargs)
    second = json.loads((tmp_path / "music.json").read_text())
    assert first["raw_file"] != second["raw_file"]
    assert (tmp_path / first["raw_file"]).read_bytes() == b"FIRST"
    assert (tmp_path / second["raw_file"]).read_bytes() == b"SECOND"
    assert second["model"] == kwargs["model"]
    assert second["query"] == kwargs["query"]
    assert second["duration"] == kwargs["duration"]


def test_unidentified_legacy_music_is_not_relabelled(monkeypatch, tmp_path):
    legacy = tmp_path / "lyria-raw.mp3"
    legacy.write_bytes(b"OLD")
    _install_fake_genai(monkeypatch, parts=[_audio_part(b"NEW")], captured={})
    monkeypatch.setattr(music.ffmpeg, "run", lambda command, timeout=None: None)
    generate_music("new brief", tmp_path, duration=10.0, api_key="key")
    metadata = json.loads((tmp_path / "music.json").read_text())
    assert (tmp_path / metadata["raw_file"]).read_bytes() == b"NEW"
    assert legacy.read_bytes() == b"OLD"


def test_generate_music_reports_an_empty_response(monkeypatch, tmp_path: Path) -> None:
    _install_fake_genai(monkeypatch, parts=[_text_part()], captured={})

    with pytest.raises(MusicError, match="no audio"):
        generate_music("calm", tmp_path, duration=10.0, api_key="key")


def test_generate_music_ignores_non_audio_inline_parts(monkeypatch, tmp_path: Path) -> None:
    _install_fake_genai(
        monkeypatch, parts=[_audio_part(b"PNG", "image/png")], captured={}
    )

    with pytest.raises(MusicError, match="no audio"):
        generate_music("calm", tmp_path, duration=10.0, api_key="key")


def test_generate_music_requires_an_api_key(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    _install_fake_genai(monkeypatch, parts=[_audio_part()], captured={})

    with pytest.raises(MusicError, match="GEMINI_API_KEY"):
        generate_music("calm", tmp_path, duration=10.0)
