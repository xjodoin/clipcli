"""Structured video understanding: one multimodal pass, grounded on local cuts.

Gemini 4 watches and listens to the whole source in one pass (a small proxy
with its soundtrack) and returns a shot map, an attributed speech transcript and
the strongest moments. Its timestamps hold up across the video, but a model
still lands a cut a few hundred milliseconds off, so shot boundaries within
_SNAP_SECONDS of a locally detected hard cut are snapped onto it: the model
says what happens, the histogram says exactly where the cut is.

The earlier carrier-frame method stays as the fallback, for when the video pass
fails. Inspired by VideoScan (arXiv:2503.09387), it reduces each stretch of
footage to a "semantic carrier" (a colour histogram), keeps a fixed budget of
them by evicting the most redundant, and reviews only those stills.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import ffmpeg
from .models import (
    Moment,
    ShotAnalysis,
    SpeechSegment,
    Transcript,
    VideoAnalysis,
    format_seconds,
)

#: Video understanding runs on Gemini 4 Hydrogen: on a 6-minute keynote it
#: matched 13/15 hard cuts and kept every timestamp inside the video, at the
#: speed of 3.8 Flash (which matched 5/15 and placed speech past the end).
#: gemini-4-carbon matched 15/15 at three times the latency.
DEFAULT_UNDERSTANDING_MODEL = "gemini-4-hydrogen"

DEFAULT_ANALYSIS_BUDGET = 32

#: A model shot boundary this close to a detected hard cut moves onto the cut.
_SNAP_SECONDS = 1.0

# Consecutive samples whose histograms correlate below this start a new shot.
_CUT_THRESHOLD = 0.55
_SAMPLE_FPS = 3.0
_MIN_SHOT_SECONDS = 0.8
# Long shots contribute one carrier candidate per stretch, so a ten-minute
# talking head still yields enough frames to describe.
_CARRIER_SPACING = 6.0

ANALYZE_SYSTEM_PROMPT = """You are a video librarian producing a compact, factual shot map of source footage.

Return JSON only. You are given representative frames sampled from a video (one or more per detected shot) with their timestamps, the list of detected shots, and possibly a transcript. Describe what the footage actually shows — no marketing language, no speculation beyond the frames.

For each shot write one dense factual sentence (subjects, setting, action, framing), transcribe any legible on-screen text, say whether people are visible, and score 1-5 how usable the shot is as montage b-roll (5 = striking, well lit, clear subject; 1 = static filler or unusable).

Schema:
{
  "summary": "two or three sentences: what this video is and what happens",
  "topics": ["short topic keywords"],
  "language": "BCP-47 code of the spoken language, or null",
  "shots": [
    {"index": 1, "description": "...", "on_screen_text": "", "people": true, "visual_score": 4}
  ]
}
"""


VIDEO_SYSTEM_PROMPT = """You are a video librarian producing a compact, factual understanding of source footage.

You watch and listen to the whole attached video. Describe what it actually shows and says — no marketing language, no speculation beyond the footage. All times are seconds from the start of the video, to 0.1s, and never past its end.

- shots: every shot in order, covering the video end to end. A new shot starts at each hard cut, dissolve or major camera change. For each: one dense factual sentence (subjects, setting, action, framing), any legible on-screen text, whether people are visible, and a 1-5 score of how usable it is as montage b-roll (5 = striking, well lit, clear subject; 1 = static filler or unusable).
- speech: everything said, verbatim, in the original language, split at speaker changes and at natural pauses (keep segments under about 20 seconds). Label the speaker with their name when the video states or shows it (an introduction, a lower third), otherwise S1, S2... consistently.
- moments: the strongest stretches for a short cut — a clear claim, an emotional turn, a striking visual, a payoff — each with why it works.
"""

ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "Two or three sentences: what this video is and what happens."},
        "topics": {"type": "array", "items": {"type": "string"}},
        "language": {"type": "string", "description": "BCP-47 code of the main spoken language, or empty."},
        "shots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "description": {"type": "string"},
                    "on_screen_text": {"type": "string"},
                    "people": {"type": "boolean"},
                    "visual_score": {"type": "integer"},
                },
                "required": ["start", "end", "description", "visual_score"],
            },
        },
        "speech": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "speaker": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["start", "end", "speaker", "text"],
            },
        },
        "moments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "why": {"type": "string"},
                },
                "required": ["start", "end", "why"],
            },
        },
    },
    "required": ["summary", "shots", "speech", "moments"],
}


class AnalyzeError(RuntimeError):
    pass


@dataclass
class _Sample:
    at: float
    hist: Any  # numpy vector; typed loosely so cv2/numpy stay lazy imports


@dataclass
class _Carrier:
    at: float
    shot: int
    hist: Any


def detect_shots(
    video: Path,
    *,
    sample_fps: float = _SAMPLE_FPS,
    threshold: float = _CUT_THRESHOLD,
    min_shot_seconds: float = _MIN_SHOT_SECONDS,
) -> tuple[list[tuple[float, float]], list[_Sample]]:
    """Histogram-correlation shot boundaries, plus the samples for carrier picking."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise AnalyzeError(f"Could not open video: {video}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 30.0
        step = max(1, int(round(fps / sample_fps)))
        samples: list[_Sample] = []
        boundaries: list[float] = []
        index = 0
        previous = None
        while True:
            grabbed = capture.grab()
            if not grabbed:
                break
            if index % step == 0:
                ok, frame = capture.retrieve()
                if ok:
                    at = index / fps
                    hist = _frame_hist(cv2, frame)
                    if previous is not None:
                        correlation = cv2.compareHist(previous, hist, cv2.HISTCMP_CORREL)
                        if correlation < threshold:
                            boundaries.append(at)
                    samples.append(_Sample(at=at, hist=hist.flatten()))
                    previous = hist
            index += 1
    finally:
        capture.release()

    if not samples:
        raise AnalyzeError(f"No decodable frames in video: {video}")
    end = samples[-1].at + 1.0 / sample_fps
    shots: list[tuple[float, float]] = []
    start = 0.0
    for boundary in [*boundaries, end]:
        if boundary - start >= min_shot_seconds or not shots:
            shots.append((start, boundary))
        else:
            # Too short to be a real shot (a flash, a wipe): merge backward.
            shots[-1] = (shots[-1][0], boundary)
        start = boundary
    return shots, samples


def _frame_hist(cv2, frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).astype("float32")


def select_carriers(
    shots: list[tuple[float, float]],
    samples: list[_Sample],
    *,
    budget: int = DEFAULT_ANALYSIS_BUDGET,
) -> list[_Carrier]:
    """One carrier per stretch of footage, evicted down to the frame budget.

    Candidates are the shot midpoints plus one per _CARRIER_SPACING inside long
    shots. Over budget, the VideoScan eviction applies: repeatedly drop the
    earlier carrier of the most similar adjacent pair — redundancy goes first,
    coverage survives.
    """
    candidates: list[_Carrier] = []
    for shot_index, (start, end) in enumerate(shots):
        length = end - start
        count = max(1, int(length // _CARRIER_SPACING))
        for slot in range(count):
            at = start + length * (slot + 0.5) / count
            candidates.append(_Carrier(at=at, shot=shot_index, hist=_nearest(samples, at).hist))

    while len(candidates) > max(1, budget):
        best_pair = 0
        best_similarity = -2.0
        for i in range(len(candidates) - 1):
            similarity = _cosine(candidates[i].hist, candidates[i + 1].hist)
            if similarity > best_similarity:
                best_similarity = similarity
                best_pair = i
        del candidates[best_pair]
    return candidates


def _nearest(samples: list[_Sample], at: float) -> _Sample:
    return min(samples, key=lambda sample: abs(sample.at - at))


def _cosine(a, b) -> float:
    import numpy as np

    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 0.0:
        return 1.0
    return float(np.dot(a, b) / denominator)


def extract_carrier_frames(
    video: Path, carriers: list[_Carrier], frames_dir: Path, *, max_width: int = 640
) -> list[Path]:
    """Write each carrier's frame as a small JPEG, sized for upload not archive."""
    import cv2

    frames_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise AnalyzeError(f"Could not open video: {video}")
    paths: list[Path] = []
    try:
        for index, carrier in enumerate(carriers, start=1):
            capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, carrier.at) * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            if width > max_width:
                scale = max_width / width
                frame = cv2.resize(frame, (max_width, int(height * scale)))
            path = frames_dir / f"{index:03d}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            paths.append(path)
    finally:
        capture.release()
    if not paths:
        raise AnalyzeError("Could not extract any carrier frames.")
    return paths


def analyze_video(
    video: Path,
    work_dir: Path,
    *,
    transcript: Transcript | None = None,
    model: str | None = None,
    budget: int = DEFAULT_ANALYSIS_BUDGET,
    api_key: str | None = None,
    force: bool = False,
    method: str = "video",
) -> VideoAnalysis:
    """Understand the footage once and cache it as analysis.json.

    method="video" watches and listens to a proxy of the whole video in one
    pass; it falls back to the carrier-frame method if that pass fails.
    A cached analysis is reused unless it came from another model or method.
    """
    model = model or DEFAULT_UNDERSTANDING_MODEL
    cached = work_dir / "analysis.json"
    if cached.exists() and not force:
        previous = VideoAnalysis.model_validate_json(cached.read_text())
        if previous.model in (None, model) and previous.method == method:
            return previous

    try:
        from google import genai
    except ImportError as exc:
        raise AnalyzeError("google-genai is not installed.") from exc

    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise AnalyzeError("Set GEMINI_API_KEY or GOOGLE_API_KEY to analyze video.")
    client = genai.Client(api_key=api_key)

    duration = ffmpeg.probe_duration(video)
    analysis: VideoAnalysis | None = None
    if method == "video":
        try:
            analysis = _analyze_whole_video(
                client, video, work_dir, transcript=transcript, model=model, duration=duration
            )
        except Exception as exc:
            print(
                f"[analyze] Whole-video pass failed ({exc}); falling back to carrier frames.",
                file=sys.stderr,
            )
    if analysis is None:
        analysis = _analyze_frames(
            client, video, work_dir, transcript=transcript, model=model, budget=budget
        )
    analysis.source = str(video)
    analysis.duration = duration
    analysis.model = model

    work_dir.mkdir(parents=True, exist_ok=True)
    cached.write_text(analysis.model_dump_json(indent=2))
    return analysis


def _analyze_whole_video(
    client: Any,
    video: Path,
    work_dir: Path,
    *,
    transcript: Transcript | None,
    model: str,
    duration: float,
) -> VideoAnalysis:
    from google.genai import types

    from .gemini import _upload_video

    work_dir.mkdir(parents=True, exist_ok=True)
    proxy = work_dir / "proxy.mp4"
    if not proxy.exists():
        ffmpeg.make_proxy(video, proxy)
    # Cuts come from the proxy: same timeline, a fraction of the decoding.
    shots, _ = detect_shots(proxy)
    cuts = [end for _, end in shots[:-1]]

    uploaded = _upload_video(client, proxy)
    try:
        response = client.models.generate_content(
            model=model,
            contents=[uploaded, _video_preamble(duration, cuts, transcript)],
            config=types.GenerateContentConfig(
                system_instruction=VIDEO_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_json_schema=ANALYSIS_SCHEMA,
                temperature=0.2,
                thinking_config=types.ThinkingConfig(thinking_level="medium"),
            ),
        )
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass
    text = getattr(response, "text", "") or ""
    (work_dir / "analysis-raw.json").write_text(text)
    return parse_video_analysis_json(text, duration=duration, cuts=cuts)


def _video_preamble(duration: float, cuts: list[float], transcript: Transcript | None) -> str:
    lines = [f"The attached video is {duration:.1f} seconds long."]
    if cuts:
        lines.append(
            "A local detector found hard cuts at these seconds (it misses dissolves and "
            "camera moves, so there may be more shots): "
            + ", ".join(f"{cut:.1f}" for cut in cuts)
        )
    if transcript is not None:
        lines.extend(
            [
                "",
                "A machine transcript of the soundtrack follows. Use it to spell names and terms, "
                "but trust what you hear when they disagree:",
                transcript.as_prompt_lines(max_chars=30_000),
            ]
        )
    lines.append("")
    lines.append("Produce the shot map, the speech and the strongest moments for the whole video.")
    return "\n".join(lines)


def parse_video_analysis_json(
    text: str, *, duration: float, cuts: list[float] | None = None
) -> VideoAnalysis:
    """Validate a whole-video pass: clamp to the video, drop the impossible, snap to cuts."""
    from .gemini import _json_payload

    data = json.loads(_json_payload(text))
    cuts = sorted(cuts or [])

    def bounds(item: dict[str, Any]) -> tuple[float, float] | None:
        try:
            start = float(item.get("start", 0.0))
            end = float(item.get("end", 0.0))
        except (TypeError, ValueError):
            return None
        start = max(0.0, start)
        end = min(duration, end) if duration > 0 else end
        if duration > 0 and start >= duration:
            return None
        if end <= start:
            return None
        return start, end

    shots: list[ShotAnalysis] = []
    for item in data.get("shots", []) or []:
        span = bounds(item)
        if span is None:
            continue
        start, end = (_snap(span[0], cuts), _snap(span[1], cuts))
        if end <= start:
            continue
        shots.append(
            ShotAnalysis(
                start=start,
                end=end,
                description=str(item.get("description", "") or ""),
                on_screen_text=str(item.get("on_screen_text", "") or ""),
                people=bool(item.get("people", False)),
                visual_score=_clamp_score(item.get("visual_score", 3)),
            )
        )
    shots.sort(key=lambda shot: shot.start)

    speech = []
    for item in data.get("speech", []) or []:
        span = bounds(item)
        if span is None or not str(item.get("text", "")).strip():
            continue
        speech.append(
            SpeechSegment(
                start=span[0],
                end=span[1],
                speaker=str(item.get("speaker", "") or ""),
                text=str(item.get("text", "")).strip(),
            )
        )
    speech.sort(key=lambda segment: segment.start)

    moments = []
    for item in data.get("moments", []) or []:
        span = bounds(item)
        if span is None:
            continue
        moments.append(Moment(start=span[0], end=span[1], why=str(item.get("why", "") or "")))

    return VideoAnalysis(
        method="video",
        summary=str(data.get("summary", "") or ""),
        topics=[str(topic) for topic in data.get("topics", []) or []],
        language=data.get("language") or None,
        shots=shots,
        speech=speech,
        moments=moments,
    )


def _snap(at: float, cuts: list[float]) -> float:
    if not cuts:
        return at
    nearest = min(cuts, key=lambda cut: abs(cut - at))
    return nearest if abs(nearest - at) <= _SNAP_SECONDS else at


def _analyze_frames(
    client: Any,
    video: Path,
    work_dir: Path,
    *,
    transcript: Transcript | None,
    model: str,
    budget: int,
) -> VideoAnalysis:
    """Fallback: carrier stills within a frame budget, reviewed once (no soundtrack)."""
    from google.genai import types

    shots, samples = detect_shots(video)
    carriers = select_carriers(shots, samples, budget=budget)
    frames = extract_carrier_frames(video, carriers, work_dir / "analysis-frames")

    contents: list[Any] = [_analysis_preamble(shots, carriers, transcript)]
    contents.extend(
        types.Part.from_bytes(data=path.read_bytes(), mime_type="image/jpeg")
        for path in frames
    )
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=ANALYZE_SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    return parse_analysis_json(getattr(response, "text", "") or "", shots)


def parse_analysis_json(text: str, shots: list[tuple[float, float]]) -> VideoAnalysis:
    """Merge the model's descriptions onto the locally detected boundaries.

    The boundaries are ours and trustworthy; the model only fills in what each
    numbered shot shows. A missing or extra entry degrades to an undescribed
    shot rather than an error.
    """
    from .gemini import _json_payload

    data = json.loads(_json_payload(text))
    described: dict[int, dict] = {}
    for item in data.get("shots", []) or []:
        try:
            described[int(item.get("index", 0))] = item
        except (TypeError, ValueError):
            continue
    analyzed = []
    for number, (start, end) in enumerate(shots, start=1):
        entry = described.get(number, {})
        analyzed.append(
            ShotAnalysis(
                start=start,
                end=end,
                description=str(entry.get("description", "") or ""),
                on_screen_text=str(entry.get("on_screen_text", "") or ""),
                people=bool(entry.get("people", False)),
                visual_score=_clamp_score(entry.get("visual_score", 3)),
            )
        )
    return VideoAnalysis(
        summary=str(data.get("summary", "") or ""),
        topics=[str(topic) for topic in data.get("topics", []) or []],
        language=data.get("language") or None,
        shots=analyzed,
    )


def _clamp_score(value: Any) -> int:
    try:
        return min(5, max(1, int(value)))
    except (TypeError, ValueError):
        return 3


def _analysis_preamble(
    shots: list[tuple[float, float]],
    carriers: list[_Carrier],
    transcript: Transcript | None,
) -> str:
    lines = [
        f"The video has {len(shots)} detected shots:",
    ]
    lines.extend(
        f"- Shot {number}: {format_seconds(start)} - {format_seconds(end)} ({start:.1f}s to {end:.1f}s)"
        for number, (start, end) in enumerate(shots, start=1)
    )
    lines.append("")
    lines.append(
        f"The {len(carriers)} attached frames are representative samples, in order; "
        "their timestamps and shots are:"
    )
    lines.extend(
        f"- Frame {number}: {format_seconds(carrier.at)} ({carrier.at:.1f}s), from shot {carrier.shot + 1}"
        for number, carrier in enumerate(carriers, start=1)
    )
    if transcript is not None:
        lines.extend(
            [
                "",
                "Machine-generated transcript (may contain recognition errors):",
                transcript.as_prompt_lines(max_chars=30_000),
            ]
        )
    lines.append("")
    lines.append("Describe every numbered shot.")
    return "\n".join(lines)
