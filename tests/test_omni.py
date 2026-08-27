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


def test_omni_is_seeded_with_the_still_at_full_resolution(tmp_path, monkeypatch) -> None:
    """Detail in the seed is detail in the shot. Omni reads the file itself and
    has no inline-payload ceiling, so downscaling it — a workaround for fal's
    403 on big data URIs — only costs quality."""
    from clipcli import promo
    from clipcli.models import PromoAsset

    seed = tmp_path / "still.png"
    seed.write_bytes(b"\x89PNG\r\n\x1a\n")
    seen: dict = {}

    class _Client:
        def create_video(self, prompt, **kwargs):
            seen["image_url"] = prompt.image_url
            return "video"

        def download(self, video, output):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"mp4")
            return output

    monkeypatch.setattr(promo, "OmniClient", lambda: _Client())
    monkeypatch.setattr(
        promo.ffmpeg, "compact_image_data_uri", lambda *a, **k: "data:image/jpeg;base64,SHRUNK"
    )
    asset = PromoAsset(kind="video", value="a slow push in", image=str(seed))

    promo._resolve_video_asset(asset, 1, tmp_path, "original", "omni", "")
    assert seen["image_url"] == str(seed)

    # SeedDance still gets the compacted copy, because fal rejects the big one.
    monkeypatch.setattr(promo, "SeedDanceClient", lambda: _Client())
    promo._resolve_video_asset(asset, 2, tmp_path, "original", "seedance", "")
    assert seen["image_url"] == "data:image/jpeg;base64,SHRUNK"
