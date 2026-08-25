"""Gemini Omni Flash video generation through the Gemini API."""

import base64
import sys
import types as pytypes
from pathlib import Path

import pytest

from clipcli.models import BrollPrompt
from clipcli.omni import OmniClient, OmniError


class _FakeVideoContent:
    def __init__(self, data=None, uri=None):
        self.data = data
        self.uri = uri


class _FakeInteraction:
    def __init__(self, video, *, status="completed"):
        self.id = "interactions/abc"
        self.status = status
        self.output_video = video


def _install_fake_genai(monkeypatch, *, interaction, captured, files=None):
    """Stand in for google.genai so the client can be exercised offline."""

    class FakeInteractions:
        def create(self, *, model, input, response_format, timeout=None):
            captured["model"] = model
            captured["input"] = input
            captured["response_format"] = response_format
            captured["timeout"] = timeout
            return interaction

    class FakeClient:
        def __init__(self, api_key=None):
            captured["api_key"] = api_key
            self.interactions = FakeInteractions()
            self.files = files or pytypes.SimpleNamespace()

    genai = pytypes.ModuleType("google.genai")
    genai.Client = FakeClient
    google = pytypes.ModuleType("google")
    google.genai = genai

    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)


def test_create_video_passes_prompt_and_ratio(monkeypatch) -> None:
    captured: dict = {}
    interaction = _FakeInteraction(_FakeVideoContent(data=base64.b64encode(b"MP4").decode()))
    _install_fake_genai(monkeypatch, interaction=interaction, captured=captured)

    client = OmniClient(api_key="key")
    result = client.create_video(BrollPrompt(at=0.0, prompt="slow push in"), ratio="16:9")

    assert captured["model"] == "gemini-omni-flash-preview"
    assert captured["input"] == "slow push in"
    assert captured["response_format"] == {"type": "video", "aspect_ratio": "16:9"}
    assert result.status == "succeeded"


def test_create_video_seeds_image_to_video(monkeypatch, tmp_path: Path) -> None:
    seed = tmp_path / "still.png"
    seed.write_bytes(b"PNGDATA")
    captured: dict = {}
    interaction = _FakeInteraction(_FakeVideoContent(data="AAAA"))
    _install_fake_genai(monkeypatch, interaction=interaction, captured=captured)

    OmniClient(api_key="key").create_video(
        BrollPrompt(at=0.0, prompt="animate this", image_url=str(seed))
    )

    image_part, text_part = captured["input"]
    assert image_part["type"] == "image"
    assert base64.b64decode(image_part["data"]) == b"PNGDATA"
    assert image_part["mime_type"] == "image/png"
    assert text_part == {"type": "text", "text": "animate this"}


def test_create_video_folds_negative_prompt_into_the_prompt(monkeypatch) -> None:
    captured: dict = {}
    interaction = _FakeInteraction(_FakeVideoContent(data="AAAA"))
    _install_fake_genai(monkeypatch, interaction=interaction, captured=captured)

    OmniClient(api_key="key").create_video(
        BrollPrompt(at=0.0, prompt="clean office", negative_prompt="clutter, text")
    )

    assert captured["input"] == "clean office\n\nAvoid: clutter, text"


def test_create_video_rejects_unsupported_ratio(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_genai(monkeypatch, interaction=_FakeInteraction(None), captured=captured)

    with pytest.raises(OmniError, match="Omni supports"):
        OmniClient(api_key="key").create_video(BrollPrompt(at=0.0, prompt="x"), ratio="4:3")


def test_create_video_reports_a_failed_interaction(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_genai(
        monkeypatch, interaction=_FakeInteraction(None, status="failed"), captured=captured
    )

    with pytest.raises(OmniError, match="failed"):
        OmniClient(api_key="key").create_video(BrollPrompt(at=0.0, prompt="x"))


def test_create_video_reports_an_empty_result(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_genai(monkeypatch, interaction=_FakeInteraction(None), captured=captured)

    with pytest.raises(OmniError, match="no video"):
        OmniClient(api_key="key").create_video(BrollPrompt(at=0.0, prompt="x"))


def test_client_requires_an_api_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(OmniError, match="GEMINI_API_KEY"):
        OmniClient()


def test_missing_seed_image_is_reported(monkeypatch, tmp_path: Path) -> None:
    captured: dict = {}
    _install_fake_genai(monkeypatch, interaction=_FakeInteraction(None), captured=captured)

    with pytest.raises(OmniError, match="seed image not found"):
        OmniClient(api_key="key").create_video(
            BrollPrompt(at=0.0, prompt="x", image_url=str(tmp_path / "gone.png"))
        )


def test_download_writes_inline_base64(monkeypatch, tmp_path: Path) -> None:
    captured: dict = {}
    interaction = _FakeInteraction(_FakeVideoContent(data=base64.b64encode(b"MP4BYTES").decode()))
    _install_fake_genai(monkeypatch, interaction=interaction, captured=captured)

    client = OmniClient(api_key="key")
    video = client.create_video(BrollPrompt(at=0.0, prompt="x"))
    output = client.download(video, tmp_path / "out" / "clip.mp4")

    assert output.read_bytes() == b"MP4BYTES"


def test_download_polls_a_uri_delivery_until_active(monkeypatch, tmp_path: Path) -> None:
    captured: dict = {}
    states = iter(["PROCESSING", "ACTIVE"])
    files = pytypes.SimpleNamespace(
        get=lambda name: pytypes.SimpleNamespace(state=next(states), name=captured.setdefault("polled", name)),
        download=lambda file: captured.setdefault("downloaded", file) and b"MP4BYTES" or b"MP4BYTES",
    )
    interaction = _FakeInteraction(
        _FakeVideoContent(uri="https://generativelanguage.googleapis.com/v1beta/files/xyz")
    )
    _install_fake_genai(monkeypatch, interaction=interaction, captured=captured, files=files)

    client = OmniClient(api_key="key", poll_interval=0.0)
    video = client.create_video(BrollPrompt(at=0.0, prompt="x"))
    output = client.download(video, tmp_path / "clip.mp4")

    assert captured["polled"] == "files/xyz"
    assert output.read_bytes() == b"MP4BYTES"
