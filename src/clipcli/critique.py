"""A machine pass over a finished cut, filed as review notes.

`clipcli review` turns a person's spoken reaction into a work order: a note
stamped with its timecode, its frame, and the scene and source file that made
that second. This does the same for the faults a model can hear and see before
anyone else has to watch — narration that drifted from the script, a word the
voice mispronounced, a term the film must not say, a visual that contradicts
its line, text too small to read, music over the voice.

Gemini 4 watches and listens to the whole render in one pass with the timing
manifest's intended narration beside it, so every finding is anchored to a
scene. Notes land in the same `feedback/` folder as the human ones, tagged as
the critique's, and a re-run replaces its own previous notes rather than
stacking on them.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from . import ffmpeg
from .analyze import DEFAULT_UNDERSTANDING_MODEL
from .review import ReviewSession, timing_for

AUTHOR = "critique"

SEVERITIES = ("blocker", "fix", "polish")
CATEGORIES = ("narration", "terms", "visual", "text", "timing", "audio")

CRITIQUE_SYSTEM_PROMPT = """You are a meticulous post-production reviewer checking a finished explainer film before it goes to a client.

You watch and listen to the whole attached video. You are given, per scene, its time range in the film and the narration that was intended for it. Report only real, specific problems a viewer or the client would notice. No praise, no restating what works, no generic advice.

Check:
- narration: the spoken words against the intended narration for that scene — missing, added or garbled words, a mispronounced name or product, an unnatural read (wrong emphasis, a robotic stumble, a cut-off ending).
- terms: any forbidden term, heard OR shown on screen.
- visual: what is on screen contradicts or lags the narration (it shows something the line is not about, or the thing the line names appears far too late).
- text: on-screen text that is cut off, overlapping, too small to read at 1080p, misspelled, or inconsistent with the narration (numbers, names, times).
- timing: a scene that holds on a static frame long after its narration ends, dead air, or a cut that lands mid-word.
- audio: music masking the voice, level jumps between scenes, clipping, silence where narration was intended.

For each problem give the exact time in seconds where it is noticeable (inside the scene it belongs to), a severity (blocker: must fix before sending; fix: should fix; polish: optional), its category, what is wrong in one sentence, and the concrete fix.
"""

#: Findings about what is on screen are re-checked against a full-resolution
#: frame: the whole-film pass watches a 720p, 12 fps proxy, and on a final cut it
#: misread "172 / 98" as "172 / 96" and a two-person icon as the letters "AL".
VERIFIED_CATEGORIES = ("text", "visual", "terms")

VERIFY_PROMPT = """A reviewer watching a low-resolution proxy of this film reported the problem below at this exact frame. You are given the full-resolution frame, plus the frames half a second before and after.

Reported problem: {problem}

Look closely at the frames. Is the reported problem actually visible? Judge only what the frames show; if the claim is about audio or about another scene, answer that it cannot be confirmed from the frames."""

VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "confirmed": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["confirmed", "reason"],
}

CRITIQUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "One or two sentences: is this cut ready, and what matters most."},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "at": {"type": "number"},
                    "severity": {"type": "string", "enum": list(SEVERITIES)},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "problem": {"type": "string"},
                    "fix": {"type": "string"},
                },
                "required": ["at", "severity", "category", "problem", "fix"],
            },
        },
    },
    "required": ["summary", "issues"],
}


class CritiqueError(RuntimeError):
    pass


def critique_video(
    video: Path,
    *,
    out_dir: Path | None = None,
    forbidden: list[str] | None = None,
    brief: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    min_severity: str = "polish",
) -> tuple[str, list[dict[str, Any]], ReviewSession]:
    """Review a render and file each finding as a note; returns (summary, notes, session)."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise CritiqueError("google-genai is not installed.") from exc

    video = video.expanduser().resolve()
    if not video.exists():
        raise CritiqueError(f"No video at {video}")
    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise CritiqueError("Set GEMINI_API_KEY or GOOGLE_API_KEY to critique a cut.")

    timing = timing_for(video)
    duration = ffmpeg.probe_duration(video)
    session = ReviewSession(video, out_dir)
    work = session.out_dir / "critique"
    work.mkdir(parents=True, exist_ok=True)
    # 720p rather than the planning proxy's 480p: legibility is one of the checks.
    proxy = ffmpeg.make_proxy(video, work / "proxy.mp4", height=720, fps=12)

    from .gemini import _upload_video

    client = genai.Client(api_key=api_key)
    uploaded = _upload_video(client, proxy)
    try:
        response = client.models.generate_content(
            model=model or DEFAULT_UNDERSTANDING_MODEL,
            contents=[uploaded, _critique_prompt(timing, duration, forbidden or [], brief)],
            config=types.GenerateContentConfig(
                system_instruction=CRITIQUE_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_json_schema=CRITIQUE_SCHEMA,
                temperature=0.2,
                thinking_config=types.ThinkingConfig(thinking_level="high"),
            ),
        )
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass
    text = getattr(response, "text", "") or ""
    (work / "critique-raw.json").write_text(text)
    summary, issues = parse_critique_json(text, duration=duration, min_severity=min_severity)

    issues, dropped = _verify_on_frames(
        client, video, issues, work, model=model or DEFAULT_UNDERSTANDING_MODEL, duration=duration
    )
    if dropped:
        (work / "critique-dropped.json").write_text(json.dumps(dropped, indent=2))
        print(
            f"[critique] {len(dropped)} on-screen finding(s) not visible at full resolution; "
            f"dropped (see {work / 'critique-dropped.json'}).",
            file=sys.stderr,
        )

    # A re-run replaces the critique's own notes; a person's notes are never touched.
    session.remove_notes_by(AUTHOR)
    filed = []
    for issue in issues:
        frame_uri = ""
        try:
            frame = ffmpeg.extract_frame(video, work / f"frame-{issue['at']:.2f}.jpg", issue["at"])
            frame_uri = ffmpeg.image_data_uri(frame)
        except Exception as exc:  # a missing frame shouldn't lose the finding
            print(f"[critique] no frame at {issue['at']:.1f}s ({exc})", file=sys.stderr)
        filed.append(
            session.add_note(
                at=issue["at"],
                text=f"[{issue['severity']} · {issue['category']}] {issue['problem']} Fix: {issue['fix']}",
                frame_data_uri=frame_uri,
                author=AUTHOR,
                severity=issue["severity"],
            )
        )
    return summary, filed, session


def _verify_on_frames(
    client: Any,
    video: Path,
    issues: list[dict[str, Any]],
    work: Path,
    *,
    model: str,
    duration: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep an on-screen finding only if the full-resolution frames show it."""
    from google.genai import types

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for issue in issues:
        if issue["category"] not in VERIFIED_CATEGORIES:
            kept.append(issue)
            continue
        parts: list[Any] = []
        try:
            for offset in (-0.5, 0.0, 0.5):
                at = min(max(0.0, issue["at"] + offset), max(0.0, duration - 0.05))
                frame = ffmpeg.extract_frame(video, work / f"verify-{issue['at']:.2f}{offset:+.1f}.png", at)
                parts.append(types.Part.from_bytes(data=frame.read_bytes(), mime_type="image/png"))
            response = client.models.generate_content(
                model=model,
                contents=[*parts, VERIFY_PROMPT.format(problem=issue["problem"])],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=VERIFY_SCHEMA,
                    temperature=0.0,
                ),
            )
            verdict = json.loads(getattr(response, "text", "") or "{}")
        except Exception as exc:  # can't check it: keep it, a person will look
            print(f"[critique] could not verify finding at {issue['at']:.1f}s ({exc})", file=sys.stderr)
            kept.append(issue)
            continue
        if verdict.get("confirmed", True):
            kept.append(issue)
        else:
            dropped.append({**issue, "verifier": verdict.get("reason", "")})
    return kept, dropped


def parse_critique_json(
    text: str, *, duration: float, min_severity: str = "polish"
) -> tuple[str, list[dict[str, Any]]]:
    from .gemini import _json_payload

    data = json.loads(_json_payload(text))
    floor = SEVERITIES.index(min_severity) if min_severity in SEVERITIES else len(SEVERITIES) - 1
    issues = []
    for item in data.get("issues", []) or []:
        try:
            at = float(item.get("at", -1))
        except (TypeError, ValueError):
            continue
        if at < 0 or (duration > 0 and at > duration):
            continue
        severity = item.get("severity") if item.get("severity") in SEVERITIES else "fix"
        if SEVERITIES.index(severity) > floor:
            continue
        category = item.get("category") if item.get("category") in CATEGORIES else "visual"
        problem = str(item.get("problem", "")).strip()
        if not problem:
            continue
        issues.append(
            {
                "at": round(at, 2),
                "severity": severity,
                "category": category,
                "problem": problem,
                "fix": str(item.get("fix", "")).strip(),
            }
        )
    issues.sort(key=lambda issue: (SEVERITIES.index(issue["severity"]), issue["at"]))
    return str(data.get("summary", "") or ""), issues


def _critique_prompt(
    timing: dict[str, Any] | None,
    duration: float,
    forbidden: list[str],
    brief: str | None,
) -> str:
    lines = [f"The attached film is {duration:.1f} seconds long."]
    if forbidden:
        lines.append(
            "Forbidden terms — must not be heard or shown anywhere: "
            + ", ".join(f'"{term}"' for term in forbidden)
        )
    if brief:
        lines.extend(["", "Client brief and notes for this cut:", brief.strip()])
    scenes = (timing or {}).get("scenes", [])
    if scenes:
        lines.extend(["", "Scenes, with the narration intended for each:"])
        for scene in scenes:
            vo = (scene.get("vo") or "").strip()
            lines.append(
                f"- Scene {scene['index']} [{scene['start']:.1f}s - {scene['end']:.1f}s] "
                f"({scene.get('asset_kind', '')}): "
                + (f'"{vo}"' if vo else "no narration (a silent beat)")
            )
    else:
        lines.append("No timing manifest was found, so check the film on its own terms.")
    lines.append("")
    lines.append("Review the whole film and report every real problem.")
    return "\n".join(lines)
