from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Word(BaseModel):
    text: str
    start: float
    end: float
    speaker: str | None = None


class TranscriptSegment(BaseModel):
    text: str
    start: float
    end: float
    speaker: str | None = None
    words: list[Word] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_bounds(self) -> "TranscriptSegment":
        if self.end <= self.start:
            raise ValueError("segment end must be after start")
        return self


class Transcript(BaseModel):
    source: str | None = None
    language: str | None = None
    segments: list[TranscriptSegment]

    def as_prompt_lines(self, max_chars: int = 90_000) -> str:
        lines: list[str] = []
        used = 0
        for segment in self.segments:
            speaker = f" {segment.speaker}:" if segment.speaker else ""
            line = (
                f"[{format_seconds(segment.start)} - {format_seconds(segment.end)}]"
                f"{speaker} {segment.text.strip()}"
            )
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)


class ShotAnalysis(BaseModel):
    """One detected shot of the source footage, described by the analysis pass."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    description: str = ""
    on_screen_text: str = ""
    people: bool = False
    visual_score: int = Field(default=3, ge=1, le=5)
    """Montage b-roll worthiness: 5 striking and well lit, 1 static filler."""


class SpeechSegment(BaseModel):
    """One stretch of speech heard in the source, attributed to a speaker."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    speaker: str = ""
    """A name when the video states or shows it (a lower third, an introduction), else S1, S2..."""
    text: str = ""


class Moment(BaseModel):
    """A stretch the understanding pass flags as strong material for a cut."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    why: str = ""


class VideoAnalysis(BaseModel):
    """A compact structured understanding of source footage: what it shows and says.

    Produced once by `clipcli analyze` — one multimodal pass that watches and
    listens to the whole video, with its shot boundaries snapped to locally
    detected cuts — and cached, so planners ground on it instead of re-watching
    the video."""

    source: str | None = None
    duration: float = 0.0
    model: str | None = None
    """The model that produced this understanding; a different one invalidates the cache."""
    method: Literal["video", "frames"] = "frames"
    """video: one pass over the footage and its soundtrack. frames: carrier stills only (fallback)."""
    summary: str = ""
    topics: list[str] = Field(default_factory=list)
    language: str | None = None
    shots: list[ShotAnalysis] = Field(default_factory=list)
    speech: list[SpeechSegment] = Field(default_factory=list)
    moments: list[Moment] = Field(default_factory=list)

    def as_prompt_block(self, max_chars: int = 40_000) -> str:
        lines = [
            "Understanding of the source video from a prior pass that watched and listened to "
            "all of it (shot boundaries are verified cut points; times are seconds):"
        ]
        if self.summary.strip():
            lines.append(f"Video summary: {self.summary.strip()}")
        if self.duration:
            lines.append(f"Duration: {self.duration:.1f}s")
        budget = [max_chars - sum(len(line) + 1 for line in lines)]

        def add(entry: str) -> bool:
            if len(entry) + 1 > budget[0]:
                return False
            lines.append(entry)
            budget[0] -= len(entry) + 1
            return True

        add("")
        add("Shots:")
        for shot in self.shots:
            entry = (
                f"- [{shot.start:.1f}s - {shot.end:.1f}s] "
                f"(visual {shot.visual_score}/5) {shot.description.strip()}"
            )
            if shot.on_screen_text.strip():
                entry += f' | on-screen text: "{shot.on_screen_text.strip()}"'
            if not add(entry):
                break
        if self.moments:
            add("")
            add("Strongest moments:")
            for moment in self.moments:
                if not add(f"- [{moment.start:.1f}s - {moment.end:.1f}s] {moment.why.strip()}"):
                    break
        if self.speech:
            add("")
            add("Speech (heard in the soundtrack):")
            for segment in self.speech:
                speaker = f" {segment.speaker}:" if segment.speaker else ""
                if not add(f"- [{segment.start:.1f}s - {segment.end:.1f}s]{speaker} {segment.text.strip()}"):
                    break
        return "\n".join(lines)

    def as_transcript(self) -> "Transcript | None":
        """The heard speech as a segment-level transcript (no word timings)."""
        segments = [
            TranscriptSegment(
                text=segment.text.strip(),
                start=segment.start,
                end=segment.end,
                speaker=segment.speaker or None,
            )
            for segment in self.speech
            if segment.text.strip() and segment.end > segment.start
        ]
        if not segments:
            return None
        return Transcript(source=self.source, language=self.language, segments=segments)


class Virality(BaseModel):
    hook_score: int = Field(default=15, ge=0, le=25)
    engagement_score: int = Field(default=15, ge=0, le=25)
    value_score: int = Field(default=15, ge=0, le=25)
    shareability_score: int = Field(default=15, ge=0, le=25)
    total_score: int = Field(default=60, ge=0, le=100)
    hook_type: str = "none"
    reasoning: str = "Selected as a solid standalone clip."


class BrollPrompt(BaseModel):
    at: float = Field(ge=0)
    duration: float = Field(default=4.0, ge=1.0, le=15.0)
    prompt: str
    negative_prompt: str | None = None
    image_url: str | None = None


class ClipPlan(BaseModel):
    title: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    summary: str
    hook: str
    caption: str
    hashtags: list[str] = Field(default_factory=list)
    virality: Virality = Field(default_factory=Virality)
    broll: list[BrollPrompt] = Field(default_factory=list)

    @field_validator("hashtags", mode="before")
    @classmethod
    def normalize_hashtags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [part.strip() for part in value.replace(",", " ").split()]
        return [
            tag if str(tag).startswith("#") else f"#{tag}"
            for tag in value
            if str(tag).strip()
        ]

    @model_validator(mode="after")
    def validate_bounds(self) -> "ClipPlan":
        if self.end <= self.start:
            raise ValueError("clip end must be after start")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start


class ClipPlanResult(BaseModel):
    summary: str
    topics: list[str] = Field(default_factory=list)
    clips: list[ClipPlan]


class PromoAsset(BaseModel):
    """A visual shown instead of source footage: a real logo, a fetched/local image, a generated still, a local video clip, a generated video, or a built motion scene."""

    kind: Literal["generate", "logo", "url", "file", "clip", "video", "motion"]
    value: str
    """Image prompt (generate), website domain (logo), direct image URL (url), local image path (file), local video path (clip), motion prompt (video), or HTML scene fragment path (motion)."""
    fit: Literal["cover", "card"] | None = None
    """Override framing: cover fills the frame, card centers on a backdrop. Defaults by kind."""
    card_color: str | None = None
    """Card backdrop color (hex like 0xFFFFFF); defaults to white for file, brand-dark otherwise."""
    accent: bool = True
    """Draw a thin brand accent line beneath a card-framed asset."""
    image: str | None = None
    """For kind="video": a seed-frame image path so SeedDance animates that exact still (image-to-video)."""
    mute: bool = False
    """For kind="video": drop the clip's own generated soundtrack instead of mixing it under the narration."""
    camera: str = ""
    """For kind="video"/"generate": the camera direction in real cinematography vocabulary — "slow push-in", "orbit", "locked off", "tracking shot"."""
    lighting: str = ""
    """For kind="video"/"generate": the light — "soft window key", "golden hour", "neon rim"."""
    style: str = ""
    """For kind="video"/"generate": a per-shot look layered on top of the plan's visual_style."""
    start: float = Field(default=0.0, ge=0)
    """For kind="clip": seconds to skip from the head of the local video."""
    speed: float = Field(default=1.0, gt=0.1, le=8.0)
    """For kind="clip": playback rate; >1 compresses a slow screen recording into the shot."""


class PromoScene(BaseModel):
    """One shot of a marketing montage: a source range, a voiceover line, and a key message."""

    start: float = Field(default=0.0, ge=0)
    end: float = Field(default=1.0, gt=0)
    """Source range. Ignored — and safely omitted — when the scene carries its own asset."""
    vo: str = ""
    key_message: str = ""
    footnote: str = ""
    """Small print under the key message — disclaimers, attributions, conditions of use."""
    duration_hint: float | None = Field(default=None, gt=0)
    asset: PromoAsset | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> "PromoScene":
        if self.end <= self.start:
            raise ValueError("scene end must be after start")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start


class PromoPlan(BaseModel):
    """A short marketing montage plan: shots, voiceover script, key messages, music."""

    title: str
    tagline: str = ""
    language: str = "en"
    target_seconds: float = Field(default=30.0, gt=0)
    music_query: str = "uplifting corporate technology music"
    vo_style: str = ""
    visual_style: str = ""
    """One shared grade for every generated shot — lens, palette, era — so the
    montage cuts like one film instead of a mood board."""
    caption_style: CaptionStyle = "outline"
    """How key messages sit on the frame: "outline" for dark footage, "box" for a
    navy plate that stays legible over bright product UI, "none" when the picture
    carries its own titles and a burned-in plate would only repeat them."""
    caption_font: str = "Arial"
    """Font for burned-in key messages and the end card. Set the film's own face
    here, or the captions read as a different design system than the picture."""
    motion_css: str = ""
    """Stylesheet layered over the motion kit for every built scene — the film's
    brand colors and any scene-specific rules, in one place."""
    scenes: list[PromoScene]

    @property
    def voiceover_script(self) -> str:
        return " ".join(scene.vo.strip() for scene in self.scenes if scene.vo.strip())


class SeedDanceVideo(BaseModel):
    id: str | None = None
    status: str | None = None
    url: str | None = None
    local_path: Path | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class RenderMode(str):
    pass


OutputMode = Literal["vertical", "vertical_auto", "vertical_left", "vertical_right", "original"]
PlannerBackend = Literal["gemini", "gemma"]
RenderStyle = Literal["viral", "clean"]
CaptionStyle = Literal["outline", "box", "none"]
VideoProvider = Literal["omni", "seedance"]
MusicProvider = Literal["lyria", "freesound", "acestep"]
SoundSource = Literal["freesound"]
SoundIntensity = Literal["low", "medium", "high"]


def format_seconds(seconds: float) -> str:
    whole = int(seconds)
    minutes, sec = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def parse_timestamp(value: str | float | int) -> float:
    if isinstance(value, (float, int)):
        return float(value)
    parts = str(value).strip().split(":")
    if not parts:
        raise ValueError("empty timestamp")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"invalid timestamp: {value}") from exc
    if len(numbers) == 1:
        return numbers[0]
    if len(numbers) == 2:
        return numbers[0] * 60 + numbers[1]
    if len(numbers) == 3:
        return numbers[0] * 3600 + numbers[1] * 60 + numbers[2]
    raise ValueError(f"invalid timestamp: {value}")
