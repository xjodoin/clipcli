"""Gemini Omni Flash video generation through the Gemini API.

An alternative to the SeedDance client for scene assets. Omni runs on the same
GEMINI_API_KEY as planning, TTS and image generation, so there is no second
vendor to bill or configure. Unlike Veo's submit/poll operations, Omni's
Interactions API returns the clip in one synchronous call; only oversized
results come back as a file URI that needs polling before download.
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path

from .models import BrollPrompt, SeedDanceVideo

DEFAULT_OMNI_MODEL = "gemini-omni-flash-preview"

# Omni takes an aspect ratio rather than free-form dimensions.
_SUPPORTED_RATIOS = {"16:9", "9:16"}


class OmniError(RuntimeError):
    pass


class OmniClient:
    """Minimal Omni client shaped like SeedDanceClient, so callers can swap."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        poll_interval: float = 5.0,
        max_wait: float = 900.0,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not self.api_key:
            raise OmniError("Set GEMINI_API_KEY or GOOGLE_API_KEY to generate Omni video.")
        self.model = model or os.environ.get("OMNI_MODEL") or DEFAULT_OMNI_MODEL
        self.poll_interval = poll_interval
        self.max_wait = max_wait

    def create_video(
        self,
        prompt: BrollPrompt,
        *,
        ratio: str = "16:9",
        resolution: str = "1080p",
        wait: bool = True,
    ) -> SeedDanceVideo:
        # `resolution` and `wait` are accepted for interface parity with the
        # other clients; Omni exposes no resolution knob and always blocks.
        del resolution, wait
        try:
            from google import genai
        except ImportError as exc:
            raise OmniError("google-genai is not installed.") from exc

        if ratio not in _SUPPORTED_RATIOS:
            raise OmniError(f"Omni supports {sorted(_SUPPORTED_RATIOS)}, not {ratio!r}.")

        text = prompt.prompt
        if prompt.negative_prompt:
            # Omni has no negative-prompt field; fold it into the prompt.
            text = f"{text}\n\nAvoid: {prompt.negative_prompt}"

        request_input: str | list
        if prompt.image_url:
            # Image-to-video: Omni animates the supplied frame, which is how
            # scene assets keep the composition that was approved as a still.
            request_input = [_image_part(prompt.image_url), {"type": "text", "text": text}]
        else:
            request_input = text

        client = genai.Client(api_key=self.api_key)
        try:
            interaction = client.interactions.create(
                model=self.model,
                input=request_input,
                response_format={"type": "video", "aspect_ratio": ratio},
                timeout=self.max_wait,
            )
        except OmniError:
            raise
        except Exception as exc:
            raise OmniError(f"Omni generation failed: {exc}") from exc

        status = getattr(interaction, "status", None)
        if status == "failed":
            raise OmniError(f"Omni generation failed: {getattr(interaction, 'id', '?')}")

        video = interaction.output_video
        if video is None or not (video.data or video.uri):
            raise OmniError(
                "Omni returned no video for the prompt. This is what a content "
                "filter looks like — it completes the interaction with a text "
                "refusal rather than reporting an error."
            )
        return SeedDanceVideo(
            id=getattr(interaction, "id", None),
            status="succeeded",
            raw={"video_b64": video.data, "video_uri": video.uri},
        )

    def download(self, video: SeedDanceVideo, output: Path) -> Path:
        data = video.raw.get("video_b64")
        uri = video.raw.get("video_uri")
        if not data and not uri:
            raise OmniError("No Omni video payload to download; generate first.")
        output.parent.mkdir(parents=True, exist_ok=True)
        if data:
            output.write_bytes(base64.b64decode(data))
            return output

        # Large clips are delivered as a Files API URI that only becomes
        # downloadable once the file finishes processing.
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - guarded in create_video
            raise OmniError("google-genai is not installed.") from exc
        client = genai.Client(api_key=self.api_key)
        name = "files/" + uri.rstrip("/").split("/")[-1]
        deadline = time.monotonic() + self.max_wait
        while True:
            info = client.files.get(name=name)
            state = getattr(info.state, "name", info.state)
            if state == "ACTIVE":
                break
            if state == "FAILED":
                raise OmniError(f"Omni video file failed to process: {uri}")
            if time.monotonic() > deadline:
                raise OmniError(f"Omni download timed out after {self.max_wait:.0f}s.")
            time.sleep(self.poll_interval)
        output.write_bytes(client.files.download(file=uri))
        return output


def _image_part(image: str) -> dict:
    """Accept a local path or a data URI as an Omni image-to-video seed."""
    if image.startswith("data:"):
        header, _, payload = image.partition(",")
        mime = header[5:].split(";")[0] or "image/jpeg"
        return {"type": "image", "data": payload, "mime_type": mime}
    path = Path(image).expanduser().resolve()
    if not path.exists():
        raise OmniError(f"Omni seed image not found: {path}")
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    return {
        "type": "image",
        "data": base64.b64encode(path.read_bytes()).decode("ascii"),
        "mime_type": mime,
    }
