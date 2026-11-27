"""Bespoke music beds from Lyria 3.5, via the Gemini API.

`sound.find_music` searches Freesound for a licensed track, which is free but
leaves the fit to luck and carries an attribution obligation. Lyria writes to the
brief instead — on the same key as planning, TTS, images and Omni video — so a montage
can have an underscore that matches its tone and length.

Lyria returns a fixed-length piece, so the result is looped and trimmed to the
edit, then handed back in the same `SoundAsset` shape `find_music` returns.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from . import ffmpeg
from .sound import SoundAsset, SoundCandidate

DEFAULT_MUSIC_MODEL = "lyria-3.5"

# A bed that fights the narration is worse than no bed at all.
UNDERSCORE_DIRECTION = (
    "Instrumental only, no vocals and no lyrics. Warm and optimistic in a major key — "
    "not melancholy, not sombre, not tense. Even dynamics so it sits under a spoken "
    "voiceover without ducking or pumping: no sudden swells, no drops, no prominent "
    "melodic hook competing with the voice. Consistent throughout."
)


class MusicError(RuntimeError):
    pass


def generate_music(
    query: str,
    output_dir: Path,
    *,
    duration: float,
    model: str | None = None,
    api_key: str | None = None,
) -> SoundAsset:
    """Generate an instrumental bed for `query`, looped and faded to `duration`."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise MusicError("google-genai is not installed.") from exc

    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise MusicError("Set GEMINI_API_KEY or GOOGLE_API_KEY to generate music.")

    model = model or os.environ.get("LYRIA_MODEL") or DEFAULT_MUSIC_MODEL
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = (
        f"Create a complete {duration:g}-second instrumental underscore. "
        f"{query.strip().rstrip('.')}. {UNDERSCORE_DIRECTION}"
    )
    # A new brief/model must never reuse an unrelated take or relabel its provenance.
    signature = json.dumps({"model": model, "prompt": prompt}, sort_keys=True)
    digest = hashlib.sha256(signature.encode()).hexdigest()[:20]
    raw = output_dir / f"lyria-{digest}.mp3"

    if not raw.exists():
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(response_modalities=["AUDIO"]),
        )
        audio = _inline_audio(response)
        if not audio:
            raise MusicError(f"Lyria returned no audio for: {query[:60]!r}")
        raw.write_bytes(audio)

    # Keep the same provenance record the Freesound path writes, so a montage's
    # music can always be accounted for at licensing review.
    candidate = SoundCandidate(
        source="lyria",
        id=model,
        title="Generated underscore",
        author="Lyria",
        page_url="",
        preview_url="",
        license=f"Generated with {model}",
        duration=duration,
        tags=query.split(),
    )
    metadata_path = output_dir / "music.json"
    metadata_path.write_text(
        json.dumps(
            {"model": model, "query": query, "prompt_direction": UNDERSCORE_DIRECTION,
             "prompt": prompt, "raw_file": raw.name, "duration": duration},
            indent=2,
        )
    )
    return SoundAsset(
        path=_fit_to_edit(raw, output_dir / "music.wav", duration=duration),
        metadata_path=metadata_path,
        candidate=candidate,
    )


def _fit_to_edit(raw: Path, output: Path, *, duration: float) -> Path:
    """Loop the generated piece to cover the edit, with a fade at each end."""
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


def _inline_audio(response: object) -> bytes | None:
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            mime = getattr(inline, "mime_type", "") or ""
            data = getattr(inline, "data", None)
            if data and mime.startswith("audio/"):
                return bytes(data)
    return None
