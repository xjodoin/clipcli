from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models import (
    BrollPrompt,
    ClipPlan,
    ClipPlanResult,
    PromoPlan,
    Transcript,
    Virality,
    parse_timestamp,
)


#: Planning runs on Gemini 4 Neon: its timestamps stay inside the footage (3.8
#: Flash placed cuts past the end of a 6-minute video) and it segments speech
#: finely, which is what choosing cut ranges needs. Video understanding itself
#: runs on analyze.DEFAULT_UNDERSTANDING_MODEL.
DEFAULT_GEMINI_MODEL = "gemini-4-neon"


SYSTEM_PROMPT = """You are a state-of-the-art short-form video producer.

Return JSON only. Select source-grounded clip ranges from the transcript. Do not invent spoken content or non-contiguous ranges.

Each clip must be a self-contained short with a strong opening hook, clear payoff, and social caption metadata. Prefer concrete claims, emotional turns, useful lessons, surprising numbers, disagreement, before/after framing, and complete mini-stories.

Never return an empty clips list when the transcript contains usable speech. If no segment is ideal, choose the strongest available contiguous range and explain the limitation in the clip summary.

The JSON schema is:
{
  "summary": "string",
  "topics": ["string"],
  "clips": [
    {
      "title": "short filename-safe title",
      "start": 12.3,
      "end": 45.6,
      "summary": "why this works",
      "hook": "the first on-screen hook",
      "caption": "social caption",
      "hashtags": ["#tag"],
      "virality": {
        "hook_score": "integer 0-25",
        "engagement_score": "integer 0-25",
        "value_score": "integer 0-25",
        "shareability_score": "integer 0-25",
        "total_score": "integer 0-100, the sum of the four scores",
        "hook_type": "question|statement|statistic|story|contrast|none",
        "reasoning": "brief grounded rationale"
      },
      "broll": [
        {
          "at": 16.0,
          "duration": 4.0,
          "prompt": "SeedDance-ready cinematic vertical video prompt",
          "negative_prompt": "optional"
        }
      ]
    }
  ]
}
"""


_SCORE = {"type": "integer", "minimum": 0, "maximum": 25}

#: Enforced on the response, so the shape (and the score scales) can't drift
#: from model to model.
CLIP_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "summary": {"type": "string"},
                    "hook": {"type": "string"},
                    "caption": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                    "virality": {
                        "type": "object",
                        "properties": {
                            "hook_score": _SCORE,
                            "engagement_score": _SCORE,
                            "value_score": _SCORE,
                            "shareability_score": _SCORE,
                            "total_score": {"type": "integer", "minimum": 0, "maximum": 100},
                            "hook_type": {
                                "type": "string",
                                "enum": ["question", "statement", "statistic", "story", "contrast", "none"],
                            },
                            "reasoning": {"type": "string"},
                        },
                        "required": [
                            "hook_score", "engagement_score", "value_score",
                            "shareability_score", "total_score", "hook_type", "reasoning",
                        ],
                    },
                    "broll": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "at": {"type": "number"},
                                "duration": {"type": "number"},
                                "prompt": {"type": "string"},
                                "negative_prompt": {"type": "string"},
                            },
                            "required": ["at", "duration", "prompt"],
                        },
                    },
                },
                "required": ["title", "start", "end", "summary", "hook", "caption", "virality"],
            },
        },
    },
    "required": ["summary", "topics", "clips"],
}


PROMO_SYSTEM_PROMPT = """You are a senior commercial editor and copywriter for product launch videos.

Return JSON only. Plan a short, high-energy marketing montage cut from the provided source video. The montage replaces the original audio with a professional voiceover and a music bed, so pick shots for their VISUAL value: product close-ups, demos, screens, audience energy, smiles, handshakes, wide establishing shots. Avoid long static talking-head shots; if a speaker shot is essential keep it under 3 seconds.

Rules:
- Write the voiceover and key messages in the requested language, in a confident, warm, advertising tone. No filler, no hedging.
- The voiceover must be grounded in what the video actually says and shows. Do not invent product claims.
- One short voiceover line per scene (max 14 words) and one optional on-screen key message per scene (max 6 words, punchy, no final period).
- Scene source ranges must use original-video timestamps in seconds and must not overlap.
- Open with the strongest visual hook, close with the product/brand promise.
- music_query is always concise English keywords for a royalty-free music search.
- visual_style is one shared cinematic grade for every generated shot — lens, palette, era, finish (e.g. "shot on a 35mm prime, warm neutral grade, soft contrast, modern tech-brand look") — so the montage cuts like one film. Always in English.

The JSON schema is:
{
  "title": "short brand/product title for the end card",
  "tagline": "one-line promise for the end card",
  "language": "fr",
  "target_seconds": 30,
  "music_query": "uplifting corporate technology music",
  "vo_style": "short direction for the narrator, in English",
  "visual_style": "one shared cinematic grade for all generated shots, in English",
  "scenes": [
    {
      "start": 12.3,
      "end": 16.1,
      "vo": "one voiceover sentence",
      "key_message": "ON-SCREEN KEY MESSAGE",
      "asset": {
        "kind": "generate|video|logo|url|file",
        "value": "image prompt, video motion prompt, organization website domain, direct image URL, or provided local file path",
        "camera": "for generate/video: the camera direction",
        "lighting": "for generate/video: the light",
        "style": "for generate/video: an optional per-shot look on top of visual_style"
      }
    }
  ]
}

The "asset" field is optional: when present the scene shows that visual instead of source footage. Use it sparingly — partner/branding cards ("logo" with the organization's website domain, or "file" with the exact path of a provided document image), a still diagram/visual the footage cannot show ("generate" with a detailed image prompt), or an animated b-roll clip ("video" with a motion prompt). Never use "generate" or "video" for a real organization's logo.

For "generate" and "video" assets, direct like a cinematographer. Put ONE subject and ONE action in "value" — generators trade stacked requirements off against each other. Put the move in "camera" using real vocabulary ("slow push-in", "orbit", "tracking shot", "locked off", "crane down", "dolly zoom" — never a vague "camera moves"), the light in "lighting" ("soft window key", "golden hour backlight", "neon rim, practical sources"), and only per-shot deviations from visual_style in "style". Camera, lighting and style are always in English.
"""


def plan_clips_with_gemini(
    transcript: Transcript,
    *,
    clips: int,
    min_seconds: int,
    max_seconds: int,
    model: str = DEFAULT_GEMINI_MODEL,
    api_key: str | None = None,
    analysis: Any | None = None,
    video: Path | None = None,
) -> ClipPlanResult:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed.") from exc

    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY to use Gemini planning.")

    client = genai.Client(api_key=api_key)
    prompt = _build_prompt(
        transcript,
        clips=clips,
        min_seconds=min_seconds,
        max_seconds=max_seconds,
        analysis=analysis,
        with_video=video is not None,
    )
    config_kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "response_mime_type": "application/json",
        "response_json_schema": CLIP_PLAN_SCHEMA,
        "temperature": 0.4,
    }
    try:
        # With footage or an understanding to reason over, choosing ranges is a
        # visual judgement too, not just reading.
        level = "medium" if (analysis is not None or video is not None) else "low"
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
    except TypeError:
        pass

    contents: list[Any] = []
    uploaded = None
    if video is not None:
        uploaded = _upload_video(client, video)
        contents.append(uploaded)
    contents.append(prompt)
    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )
    finally:
        if uploaded is not None and getattr(uploaded, "name", None):
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass
    text = getattr(response, "text", "") or ""
    return parse_plan_json(text, min_seconds=min_seconds, max_seconds=max_seconds)


def plan_promo_with_gemini(
    transcript: Transcript | None,
    *,
    video: Path | None = None,
    duration: float = 30.0,
    scenes: int = 6,
    language: str | None = None,
    video_duration: float | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    api_key: str | None = None,
    document: Any | None = None,
    analysis: Any | None = None,
    raw_path: Path | None = None,
) -> PromoPlan:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed.") from exc

    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY to use Gemini planning.")
    if transcript is None and video is None and analysis is None:
        raise ValueError("Promo planning needs a transcript, a video, or an analysis.")

    client = genai.Client(api_key=api_key)
    prompt = _build_promo_prompt(
        transcript,
        duration=duration,
        scenes=scenes,
        language=language,
        with_video=video is not None,
        video_duration=video_duration,
        document=document,
        analysis=analysis,
    )
    contents: list[Any] = []
    uploaded = None
    if video is not None:
        uploaded = _upload_video(client, video)
        contents.append(uploaded)
    contents.append(prompt)

    config_kwargs: dict[str, Any] = {
        "system_instruction": PROMO_SYSTEM_PROMPT,
        "response_mime_type": "application/json",
        "temperature": 0.5,
    }
    try:
        # Shot selection needs real visual reasoning over the footage; plan with
        # a higher thinking budget than transcript-only clip planning.
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="high")
    except TypeError:
        pass

    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )
    finally:
        if uploaded is not None and getattr(uploaded, "name", None):
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass
    text = getattr(response, "text", "") or ""
    if raw_path is not None:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(text)
    return parse_promo_json(text, video_duration=video_duration)


def parse_promo_json(text: str, *, video_duration: float | None = None) -> PromoPlan:
    data = json.loads(_json_payload(text))
    scenes = []
    for item in data.get("scenes", []) or []:
        scene = dict(item)
        if "start" in scene:
            scene["start"] = parse_timestamp(scene["start"])
        if "end" in scene:
            scene["end"] = parse_timestamp(scene["end"])
        if video_duration is not None and not scene.get("asset"):
            # Drop hallucinated out-of-range shots; only trim ones that overrun
            # slightly. Asset scenes don't read the source, so they are exempt.
            if float(scene.get("start", 0.0)) >= video_duration - 1.0:
                continue
            scene["end"] = min(float(scene.get("end", scene["start"] + 3.0)), video_duration)
            if scene["end"] <= scene["start"]:
                continue
        scene.setdefault("vo", scene.get("voiceover", ""))
        scene.setdefault("key_message", scene.get("text", ""))
        scenes.append(scene)
    data["scenes"] = scenes
    try:
        plan = PromoPlan.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Gemini returned invalid promo JSON: {exc}") from exc
    if not plan.scenes:
        raise ValueError("Gemini returned a promo plan with no usable scenes.")
    return plan


def _build_promo_prompt(
    transcript: Transcript | None,
    *,
    duration: float,
    scenes: int,
    language: str | None,
    with_video: bool,
    video_duration: float | None = None,
    document: Any | None = None,
    analysis: Any | None = None,
) -> str:
    target_language = language or (transcript.language if transcript else None) or "the source language"
    lines = [
        f"Plan a marketing montage of about {duration:.0f} seconds with {max(3, scenes - 1)} to {scenes + 1} scenes.",
        "",
        "Constraints:",
        f"- Write voiceover, key messages, title, and tagline in: {target_language}.",
        (
            "- Anchor the montage on the video's central announcement: name the specific "
            "product or project being launched and make every voiceover line tell its "
            "story (what it is, who it serves, what it promises) instead of generic praise."
        ),
    ]
    if video_duration is not None:
        lines.append(
            f"- The source video is {video_duration:.0f} seconds long. Every scene start and end "
            f"must be real timestamps between 0 and {video_duration:.0f} seconds."
        )
    lines += [
        f'- Set "language" to the BCP-47 code of that language and "target_seconds" to {duration:.0f}.',
        (
            f"- HARD LIMIT: the combined voiceover lines must total at most {int(duration * 1.7)} words "
            "so the narration fits the target duration. Short, punchy sentences."
        ),
    ]
    if with_video:
        lines.append(
            "- Watch the attached video and choose visually strong, non-overlapping shots; "
            "timestamps must match the attached video."
        )
    if analysis is not None:
        lines.extend(
            [
                "",
                analysis.as_prompt_block(),
                (
                    "Use this understanding to choose scene ranges: prefer shots with a high "
                    "visual score and the flagged strongest moments, align scene starts with "
                    "the mapped shot boundaries, never plan a scene across footage the map "
                    "describes as filler, and ground the voiceover in the speech heard."
                ),
            ]
        )
    if document is not None:
        lines.extend(["", document.as_prompt_block()])
        if getattr(document, "images", None):
            lines.append(
                "Images extracted from the document are available as scene assets — "
                "reference them with asset kind \"file\" and the exact path:"
            )
            lines.extend(f"- {image}" for image in document.images)
    if transcript is not None:
        lines.extend(
            [
                "- The transcript below is machine-generated and may contain recognition errors; "
                "trust the video audio over the transcript when they disagree.",
                "",
                "Transcript:",
                transcript.as_prompt_lines(),
            ]
        )
    return "\n".join(lines)


def _upload_video(client: Any, video: Path, *, timeout: float = 600.0) -> Any:
    uploaded = client.files.upload(file=str(video))
    waited = 0.0
    interval = 5.0
    while str(getattr(uploaded, "state", "")).upper().endswith("PROCESSING"):
        if waited >= timeout:
            raise RuntimeError(f"Gemini file processing timed out for {video.name}")
        time.sleep(interval)
        waited += interval
        uploaded = client.files.get(name=uploaded.name)
    state = str(getattr(uploaded, "state", "")).upper()
    if not state.endswith("ACTIVE"):
        raise RuntimeError(f"Gemini file upload failed for {video.name}: {state or 'unknown state'}")
    return uploaded


def parse_plan_json(
    text: str,
    *,
    min_seconds: int | None = None,
    max_seconds: int | None = None,
) -> ClipPlanResult:
    data = json.loads(_json_payload(text))
    if isinstance(data, list):
        data = {"summary": "", "topics": [], "clips": data}
    if "clips" not in data and "most_relevant_segments" in data:
        data["clips"] = data["most_relevant_segments"]
    if "topics" not in data and "key_topics" in data:
        data["topics"] = data["key_topics"]
    data["clips"] = [_normalize_clip(item) for item in data.get("clips", [])]
    try:
        result = ClipPlanResult.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Gemini returned invalid clip JSON: {exc}") from exc

    if min_seconds is not None or max_seconds is not None:
        filtered = []
        for clip in result.clips:
            if min_seconds is not None and clip.duration < min_seconds:
                continue
            if max_seconds is not None and clip.duration > max_seconds:
                continue
            filtered.append(clip)
        result.clips = filtered
    return result


def _build_prompt(
    transcript: Transcript,
    *,
    clips: int,
    min_seconds: int,
    max_seconds: int,
    analysis: Any | None = None,
    with_video: bool = False,
) -> str:
    lines = [
        f"Select the best {clips} clips from this video.",
        "",
        "Constraints:",
        f"- Each clip must be {min_seconds}-{max_seconds} seconds.",
        "- Times must refer to the original source video.",
        "- Ground every clip in what is actually said; never invent spoken content.",
        "- Include 1-3 SeedDance b-roll prompts per clip only when visuals would materially improve the edit.",
        "- Return the highest-value clips first.",
        "- Return at least one clip when the video contains speech. Do not return an empty clips list just because the content is formal, technical, French, or not obviously viral.",
        "- If the speech is not in English, keep clip timing grounded in the original and write metadata in concise English.",
    ]
    if with_video:
        lines.append(
            "- Watch the attached video: prefer ranges whose picture holds up too (a clear "
            "speaker, a demo, a reaction), and start where the speaker starts a thought."
        )
    if analysis is not None:
        lines.extend(
            [
                "",
                analysis.as_prompt_block(),
                (
                    "Use this understanding to choose ranges: favour the strongest moments, "
                    "start and end clips on sentence boundaries from the speech, and avoid "
                    "ranges the shot map describes as filler. Speaker names come from the video."
                ),
            ]
        )
    lines.extend(
        [
            "",
            "Transcript (word-timed; the clip times you return are cut against it):",
            transcript.as_prompt_lines(),
        ]
    )
    return "\n".join(lines) + "\n"


def _json_payload(text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    start = min([idx for idx in (text.find("{"), text.find("[")) if idx >= 0], default=-1)
    if start < 0:
        raise ValueError("No JSON object found in Gemini response")
    return text[start:].strip()


_SUB_SCORES = ("hook_score", "engagement_score", "value_score", "shareability_score")


def _rescale_virality(virality: dict[str, Any]) -> dict[str, Any]:
    """Bring scores a model gave on another scale (e.g. each out of 100) back to 0-25."""
    scores: dict[str, float] = {}
    for key in _SUB_SCORES:
        try:
            scores[key] = float(virality[key])
        except (KeyError, TypeError, ValueError):
            continue
    if scores and max(scores.values()) > 25:
        factor = 25.0 / (100.0 if max(scores.values()) <= 100 else max(scores.values()))
        for key, value in scores.items():
            virality[key] = int(round(value * factor))
    for key in _SUB_SCORES:
        if key in virality:
            try:
                virality[key] = min(25, max(0, int(virality[key])))
            except (TypeError, ValueError):
                virality.pop(key)
    present = [virality[key] for key in _SUB_SCORES if key in virality]
    if len(present) == len(_SUB_SCORES):
        virality["total_score"] = sum(present)
    elif "total_score" in virality:
        try:
            virality["total_score"] = min(100, max(0, int(virality["total_score"])))
        except (TypeError, ValueError):
            virality.pop("total_score")
    return virality


def _normalize_clip(item: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(item)
    for key in ("start", "start_time"):
        if key in item:
            normalized["start"] = parse_timestamp(item[key])
            break
    for key in ("end", "end_time"):
        if key in item:
            normalized["end"] = parse_timestamp(item[key])
            break
    virality = dict(normalized.get("virality") or {})
    if "virality_reasoning" in virality and "reasoning" not in virality:
        virality["reasoning"] = virality["virality_reasoning"]
    virality = _rescale_virality(virality)
    normalized["virality"] = Virality.model_validate(virality).model_dump()
    normalized["broll"] = [
        BrollPrompt(
            at=parse_timestamp(entry.get("at", entry.get("timestamp", normalized["start"]))),
            duration=float(entry.get("duration", 4.0)),
            prompt=str(entry.get("prompt") or entry.get("search_term") or entry.get("visual") or ""),
            negative_prompt=entry.get("negative_prompt"),
        ).model_dump()
        for entry in normalized.get("broll", []) or normalized.get("broll_opportunities", []) or []
        if entry.get("prompt") or entry.get("search_term") or entry.get("visual")
    ]
    normalized.setdefault("title", f"clip-{int(normalized.get('start', 0))}")
    normalized.setdefault("summary", normalized.get("reasoning", "Selected clip candidate."))
    normalized.setdefault("hook", normalized.get("text", normalized["title"]))
    normalized.setdefault("caption", normalized["hook"])
    return normalized
