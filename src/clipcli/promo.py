from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import assets, ffmpeg, motion
from .beats import detect_onsets
from .captions import write_promo_overlays
from .document import load_document
from .gemini import DEFAULT_GEMINI_MODEL, parse_promo_json, plan_promo_with_gemini
from .gemma import DEFAULT_GEMMA_MODEL, plan_promo_with_gemma
from .models import (
    BrollPrompt,
    MusicProvider,
    OutputMode,
    PlannerBackend,
    PromoPlan,
    PromoScene,
    RenderStyle,
    Transcript,
    VideoProvider,
)
from .acestep import generate_music_acestep
from .music import generate_music
from .seedance import SeedDanceClient
from .sound import find_music
from .transcribe import load_transcript
from .tts import DEFAULT_TTS_MODEL, VoiceoverLine, VoiceoverProvider, synthesize_voiceover_lines
from .omni import OmniClient

DEFAULT_VO_STYLE = "Read in a confident, warm, energetic advertising tone, at a brisk pace"


@dataclass
class PromoOptions:
    source: Path | None
    """Source footage to cut from. None for a storyboard build, where every scene brings its own asset."""
    output_dir: Path
    duration: float = 30.0
    scenes: int = 6
    mode: OutputMode = "original"
    crop_x: float | None = None
    render_style: RenderStyle = "viral"
    language: str | None = None
    planner: PlannerBackend = "gemini"
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemma_model: str = DEFAULT_GEMMA_MODEL
    transcript_path: Path | None = None
    plan_path: Path | None = None
    document_path: Path | None = None
    analyze: bool | None = None
    """Understand the source first (one Gemini 4 pass over picture and sound, cached) and
    ground planning on it. None: on with the Gemini planner, off with local Gemma, which
    should not upload the footage unless asked."""
    understanding_model: str | None = None
    """Model for that pass; None uses analyze.DEFAULT_UNDERSTANDING_MODEL."""
    video_planning: bool = True
    vo_provider: VoiceoverProvider = "gemini"
    vo_voice: str | None = None
    vo_exaggeration: float = 0.5
    vo_pace: float | None = None
    """Target narration pace in words per minute; retimes takes that drift off it."""
    tts_model: str = DEFAULT_TTS_MODEL
    music: bool = True
    music_query: str | None = None
    music_file: Path | None = None
    music_volume: float = 0.45
    video_provider: VideoProvider = "omni"
    """Engine for kind="video" scene assets. Gemini Omni Flash runs on the Gemini key; SeedDance needs fal/Ark."""
    music_provider: MusicProvider = "lyria"
    """Music bed: generate one with Lyria 3, or search Freesound for a licensed track."""
    scene_audio: bool = True
    """Mix each generated video scene's own soundtrack (Omni generates one) under the narration."""
    scene_audio_volume: float = 0.18
    beat_sync: bool = True
    """Nudge scene cuts onto the music's onsets, within what the narration allows."""
    transition_seconds: float = 0.35
    end_card: bool = True
    end_card_seconds: float = 3.0
    min_scene_seconds: float = 2.2
    max_scene_seconds: float = 8.0


@dataclass
class PromoResult:
    plan: Path
    video: Path
    voiceover: list[Path] = field(default_factory=list)
    music: Path | None = None
    duration: float = 0.0
    timing: Path | None = None


@dataclass
class _TimedScene:
    scene: PromoScene
    start: float
    duration: float
    vo: VoiceoverLine | None = None
    montage_start: float = 0.0


def generate_promo(options: PromoOptions) -> PromoResult:
    ffmpeg.ensure_ffmpeg()
    source: Path | None = None
    if options.source is not None:
        source = options.source.expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(source)

    work_dir = options.output_dir / "work"
    options.output_dir.mkdir(parents=True, exist_ok=True)
    video_duration = ffmpeg.probe_duration(source) if source is not None else 0.0

    plan = _load_or_plan(options, source, work_dir, video_duration)
    if source is None:
        missing = [index for index, scene in enumerate(plan.scenes, start=1) if scene.asset is None]
        if missing:
            raise ValueError(
                "Storyboard build has no source footage, so every scene needs an asset. "
                f"Scenes without one: {missing}"
            )
    plan_path = options.output_dir / "promo-plan.json"
    plan_path.write_text(plan.model_dump_json(indent=2))

    timed = _synthesize_and_time(options, plan, work_dir, video_duration)

    # The music comes before the picture is cut so the cuts can land on it.
    music_path = _resolve_music(options, plan, work_dir, timed)
    if options.beat_sync and music_path is not None and len(timed) > 1:
        onsets = detect_onsets(music_path)
        if onsets:
            _snap_to_beats(timed, onsets, options, video_duration)

    segments = [
        _render_scene_segment(
            item,
            index,
            source,
            work_dir,
            options,
            visual_style=plan.visual_style,
            motion_css=plan.motion_css,
        )
        for index, item in enumerate(timed, start=1)
    ]
    if options.end_card:
        segments.append(
            ffmpeg.make_end_card(
                work_dir / "segments" / "end-card.mp4",
                duration=options.end_card_seconds,
                mode=options.mode,
            )
        )

    total, end_card_start = _montage_timing(timed, options)
    captions = _write_overlays(plan, timed, options, total, end_card_start)
    timing_path = _write_timing(plan, timed, options, total, end_card_start)

    silent = ffmpeg.concat_montage(
        segments,
        work_dir / "montage-silent.mp4",
        transition_duration=options.transition_seconds,
        render_style=options.render_style,
        captions=captions,
    )

    ambience = _collect_scene_audio(timed, work_dir) if options.scene_audio else []

    voiceover = [
        (item.vo.path, item.montage_start + _vo_lead(index, options))
        for index, item in enumerate(timed)
        if item.vo is not None
    ]
    output = options.output_dir / "promo.mp4"
    ffmpeg.mix_voiceover_music(
        silent,
        voiceover,
        output,
        music=music_path,
        duration=total,
        music_volume=options.music_volume,
        ambience=ambience,
        ambience_volume=options.scene_audio_volume,
    )

    return PromoResult(
        plan=plan_path,
        video=output,
        voiceover=[path for path, _offset in voiceover],
        music=music_path,
        duration=total,
        timing=timing_path,
    )


def _load_or_plan(
    options: PromoOptions,
    source: Path | None,
    work_dir: Path,
    video_duration: float,
) -> PromoPlan:
    if options.plan_path:
        return parse_promo_json(
            options.plan_path.read_text(),
            video_duration=video_duration if source is not None else None,
        )
    if source is None:
        raise ValueError("A storyboard build needs --plan; there is no footage to plan against.")
    transcript: Transcript | None = None
    if options.transcript_path:
        transcript = load_transcript(options.transcript_path)
    document = None
    if options.document_path:
        # Run-of-show / brief: authoritative names and messaging, plus any
        # embedded visuals (logos, banners) extracted as usable scene assets.
        document = load_document(options.document_path, media_dir=work_dir / "doc-media")
    analysis = None
    analyze = options.analyze if options.analyze is not None else options.planner == "gemini"
    if analyze:
        # A cached shot map grounds planning on real boundaries and honest
        # visual quality; losing it only loses the grounding, not the plan.
        try:
            from .analyze import analyze_video

            analysis = analyze_video(
                source, work_dir, transcript=transcript, model=options.understanding_model
            )
        except Exception as exc:
            print(
                f"[promo] Video analysis failed ({exc}); planning without the shot map.",
                file=sys.stderr,
            )
    if options.planner == "gemma":
        # Local multimodal planning: Gemma 4 on MLX watches keyframes and listens
        # to the soundtrack on-device; no proxy upload needed. WhisperX text and
        # Gemma's own listening notes complement each other, so transcribe when
        # no transcript was supplied.
        if transcript is None and analysis is not None:
            # The understanding pass already heard the soundtrack.
            transcript = analysis.as_transcript()
        if transcript is None:
            transcript = _transcribe_for_gemma(source, work_dir)
        return plan_promo_with_gemma(
            transcript,
            video=source if options.video_planning else None,
            duration=options.duration,
            scenes=options.scenes,
            language=options.language,
            video_duration=video_duration,
            model=options.gemma_model,
            work_dir=work_dir,
            document=document,
            analysis=analysis,
            raw_path=work_dir / "promo-plan-raw.json",
        )
    proxy: Path | None = None
    if options.video_planning:
        proxy = work_dir / "proxy.mp4"
        if not proxy.exists():
            ffmpeg.make_proxy(source, proxy)
    return plan_promo_with_gemini(
        transcript,
        video=proxy,
        duration=options.duration,
        scenes=options.scenes,
        language=options.language,
        video_duration=video_duration,
        model=options.gemini_model,
        document=document,
        analysis=analysis,
        raw_path=work_dir / "promo-plan-raw.json",
    )


def _compose_shot_prompt(asset, visual_style: str = "") -> str:
    """Layer the shot grammar generators parse best: subject, camera, light, style.

    A single prose block makes the model trade the requirements off against
    each other; labelled layers read as separate commands. The plan-wide
    visual_style rides on every shot so the montage cuts like one film.
    """
    parts = [asset.value.strip()]
    if asset.camera.strip():
        parts.append(f"Camera: {asset.camera.strip()}.")
    if asset.lighting.strip():
        parts.append(f"Lighting: {asset.lighting.strip()}.")
    look = ", ".join(part for part in (asset.style.strip(), visual_style.strip()) if part)
    if look:
        parts.append(f"Style: {look}.")
    return " ".join(parts)


def _render_scene_segment(
    item: _TimedScene,
    index: int,
    source: Path | None,
    work_dir: Path,
    options: PromoOptions,
    visual_style: str = "",
    motion_css: str = "",
) -> Path:
    output = work_dir / "segments" / f"{index:02d}.mp4"
    asset = item.scene.asset
    if asset is None:
        assert source is not None  # guaranteed by the storyboard check in generate_promo
        return ffmpeg.render_montage_segment(
            source,
            output,
            start=item.start,
            duration=item.duration,
            mode=options.mode,
            crop_x=options.crop_x,
        )
    if asset.kind == "motion":
        # A scene built from HTML: a diagram, a flow, a mockup the product can't
        # screen-record.
        return ffmpeg.render_video_segment(
            _resolve_motion_asset(asset, index, work_dir, item.duration, motion_css),
            output,
            duration=item.duration,
            mode=options.mode,
            crop_x=options.crop_x,
            start=asset.start,
            speed=asset.speed,
        )
    if asset.kind == "clip":
        # A recording we already have on disk — screen capture, stock, a prior render.
        clip = Path(asset.value).expanduser().resolve()
        if not clip.exists():
            raise FileNotFoundError(f"Scene {index} clip not found: {clip}")
        _warn_if_clip_loops(clip, asset, item.duration, index)
        return ffmpeg.render_video_segment(
            clip,
            output,
            duration=item.duration,
            mode=options.mode,
            crop_x=options.crop_x,
            start=asset.start,
            speed=asset.speed,
        )
    if asset.kind == "video":
        try:
            return ffmpeg.render_video_segment(
                _resolve_video_asset(
                    asset, index, work_dir, options.mode, options.video_provider, visual_style
                ),
                output,
                duration=item.duration,
                mode=options.mode,
                crop_x=options.crop_x,
                # Generators pad the frame: e.g. 1920x1072 inside 1920x1080.
                trim_bars=True,
            )
        except Exception as exc:
            if not asset.image:
                raise
            # SeedDance unavailable (e.g. exhausted balance): fall back to the
            # seed still as a Ken Burns cover so the montage still renders.
            print(f"[promo] Video generation failed for scene {index} ({exc}); using the seed still.", file=sys.stderr)
            return ffmpeg.render_image_segment(
                Path(asset.image).expanduser().resolve(),
                output,
                duration=item.duration,
                mode=options.mode,
                fit="cover",
            )
    # Real logos stay crisp on a card; generated visuals fill the frame.
    fit = asset.fit or ("cover" if asset.kind == "generate" else "card")
    # Document-extracted logos usually sit on white; fetched ones on transparency.
    card_color = asset.card_color or ("0xFFFFFF" if asset.kind == "file" else "0x0E1320")
    return ffmpeg.render_image_segment(
        _resolve_asset(asset, index, work_dir, visual_style),
        output,
        duration=item.duration,
        mode=options.mode,
        fit=fit,
        card_color=card_color,
        accent=asset.accent,
    )


#: Extra playing time given to every built scene. The montage trims the tail;
#: a scene that runs out of picture freezes on its last frame instead.
MOTION_HEADROOM = 0.4


def _resolve_motion_asset(
    asset, index: int, work_dir: Path, duration: float, motion_css: str
) -> Path:
    """Render a built scene, reusing the last render when nothing has changed.

    `start` lets two consecutive scenes ride one built scene — the diagram keeps
    playing while the narration moves on — so the render has to cover the offset
    as well as the shot.
    """
    fragment = Path(asset.value).expanduser().resolve()
    stylesheets = [Path(motion_css).expanduser().resolve()] if motion_css else []
    # Named by the scene, not by its position: inserting a shot early in a film
    # would otherwise re-render every built scene after it.
    return motion.render_scene_cached(
        fragment,
        work_dir / "motion" / f"{fragment.stem}.mp4",
        seconds=asset.start + duration * asset.speed + MOTION_HEADROOM,
        css=stylesheets,
    )


def _warn_if_clip_loops(clip: Path, asset, duration: float, index: int) -> None:
    """Warn when a recording is too short for its shot and will visibly restart.

    Scene lengths are set by narration, so a clip that looked long enough in the
    plan can come up short once the voiceover is measured. Looping is silent in
    the render and obvious on screen, so say so while it can still be fixed.
    """
    try:
        available = ffmpeg.probe_duration(clip)
    except Exception:
        return
    usable = max(0.0, available - asset.start) / asset.speed
    if usable + 0.05 < duration:
        print(
            f"[promo] Scene {index}: {clip.name} gives {usable:.1f}s from start="
            f"{asset.start:.1f}s at {asset.speed:.2f}x, but the shot runs "
            f"{duration:.1f}s — it will loop. Trim the scene, lower speed, or "
            f"record more.",
            file=sys.stderr,
        )


# Formats the still-image renderer can't loop directly; normalize to a PNG frame.
_NON_STILL_SUFFIXES = {".gif", ".webp", ".apng"}


def _asset_suffix(asset) -> str:
    if asset.kind != "file":
        return ".png"
    suffix = Path(asset.value).suffix.lower()
    if not suffix or suffix in _NON_STILL_SUFFIXES:
        return ".png"
    return suffix


def _resolve_asset(asset, index: int, work_dir: Path, visual_style: str = "") -> Path:
    """Fetch, copy, or generate a scene asset; cached so --plan re-renders stay cheap."""
    output = work_dir / "assets" / f"{index:02d}{_asset_suffix(asset)}"
    if output.exists():
        return output
    if asset.kind == "generate":
        return assets.generate_image(_compose_shot_prompt(asset, visual_style), output)
    if asset.kind == "logo":
        return assets.fetch_logo(asset.value, output)
    if asset.kind == "file":
        source = Path(asset.value).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"Asset file not found: {source}")
        output.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix.lower() in _NON_STILL_SUFFIXES:
            # Animated/odd formats (e.g. a logo GIF) -> a single still frame.
            ffmpeg.extract_frame(source, output, 0.0)
        else:
            shutil.copyfile(source, output)
        return output
    return assets.fetch_image_url(asset.value, output)


_MODE_RATIO = {
    "original": "16:9",
    "vertical": "9:16",
    "vertical_auto": "9:16",
    "vertical_left": "9:16",
    "vertical_right": "9:16",
}


def _resolve_video_asset(
    asset,
    index: int,
    work_dir: Path,
    mode: OutputMode,
    provider: VideoProvider = "omni",
    visual_style: str = "",
) -> Path:
    """Generate (once, then cache) a clip for a video scene asset."""
    output = work_dir / "assets" / f"{index:02d}.mp4"
    if output.exists():
        return output
    image_url = None
    if asset.image:
        seed = Path(asset.image).expanduser().resolve()
        if not seed.exists():
            raise FileNotFoundError(f"Seed image not found: {seed}")
        # Seeding with the approved still is what makes the shot animate the
        # composition someone signed off on, rather than inventing a new one.
        if provider == "omni":
            # Omni reads the file directly and has no inline-payload ceiling, so
            # it gets the still at full resolution. Detail in the seed is detail
            # in the shot: a downscaled frame comes back softer and drifts more.
            image_url = str(seed)
        else:
            # fal 403s on inline data URIs past ~0.7 MB base64, so SeedDance gets
            # a compacted copy — enough for composition, which is all it needs.
            image_url = ffmpeg.compact_image_data_uri(seed, work_dir / "assets" / f"{index:02d}-seed")
    client = OmniClient() if provider == "omni" else SeedDanceClient()
    video = client.create_video(
        BrollPrompt(
            at=0.0,
            duration=8.0,
            prompt=_compose_shot_prompt(asset, visual_style),
            image_url=image_url,
        ),
        ratio=_MODE_RATIO.get(mode, "16:9"),
        resolution="1080p",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    return client.download(video, output)


def _transcribe_for_gemma(source: Path, work_dir: Path) -> Transcript | None:
    """Best-effort WhisperX transcript for local planning; cached in the work dir."""
    cached = work_dir / "transcript.json"
    if cached.exists():
        return load_transcript(cached)
    try:
        from .transcribe import save_transcript, transcribe_with_whisperx

        audio = ffmpeg.extract_audio(source, work_dir / "transcribe-audio-16k.wav")
        transcript = transcribe_with_whisperx(audio)
        save_transcript(transcript, cached)
        return transcript
    except Exception:
        # Local planning still grounds on frames and Gemma's listening notes.
        return None


def _synthesize_and_time(
    options: PromoOptions,
    plan: PromoPlan,
    work_dir: Path,
    video_duration: float,
) -> list[_TimedScene]:
    vo_scenes = [scene for scene in plan.scenes if scene.vo.strip()]
    vo_lines: list[VoiceoverLine] = []
    if vo_scenes:
        vo_lines = synthesize_voiceover_lines(
            [scene.vo for scene in vo_scenes],
            work_dir / "voiceover",
            provider=options.vo_provider,
            voice=_resolve_vo_voice(options, work_dir),
            style=plan.vo_style or DEFAULT_VO_STYLE,
            language=options.language or plan.language,
            exaggeration=options.vo_exaggeration,
            model=options.tts_model,
            pace_wpm=options.vo_pace,
        )
    by_scene = dict(zip((id(scene) for scene in vo_scenes), vo_lines))

    durations: list[float] = []
    for scene in plan.scenes:
        vo = by_scene.get(id(scene))
        if vo is not None:
            duration = max(options.min_scene_seconds, vo.duration + 0.7)
        else:
            duration = scene.duration_hint or scene.duration
            duration = min(options.max_scene_seconds, max(options.min_scene_seconds, duration))
        durations.append(duration)

    # A fast narrator can leave the cut well short of the target; let the shots
    # breathe a little instead of rushing, without stretching any scene too far.
    transitions = options.transition_seconds * (len(durations) - 1 + (1 if options.end_card else 0))
    projected = sum(durations) - transitions + (options.end_card_seconds if options.end_card else 0.0)
    deficit = options.duration - projected
    if deficit > 1.0:
        bonus = min(1.5, deficit / len(durations))
        durations = [duration + bonus for duration in durations]

    timed: list[_TimedScene] = []
    cursor: float | None = None
    for scene, duration in zip(plan.scenes, durations):
        vo = by_scene.get(id(scene))
        start = scene.start
        if scene.asset is None:
            # Scene durations stretch to fit narration, so consecutive shots can end up
            # replaying the same footage; nudge small overlaps forward past the last shot.
            if cursor is not None and start < cursor and cursor - start < 10.0:
                start = cursor
            if start + duration > video_duration:
                start = max(0.0, video_duration - duration)
                duration = min(duration, video_duration - start)
            cursor = start + duration
        timed.append(_TimedScene(scene=scene, start=start, duration=duration, vo=vo))

    _assign_montage_starts(timed, options)
    return timed


def _assign_montage_starts(timed: list[_TimedScene], options: PromoOptions) -> None:
    montage_start = 0.0
    for index, item in enumerate(timed):
        item.montage_start = montage_start
        montage_start += item.duration
        if index < len(timed) - 1 or options.end_card:
            montage_start -= min(
                options.transition_seconds, item.duration / 2, _next_duration(timed, index, options) / 2
            )


def _resolve_music(
    options: PromoOptions,
    plan: PromoPlan,
    work_dir: Path,
    timed: list[_TimedScene],
) -> Path | None:
    if options.music_file is not None:
        return options.music_file.expanduser().resolve()
    if not options.music:
        return None
    total, _end_card_start = _montage_timing(timed, options)
    query = options.music_query or plan.music_query
    if options.music_provider == "lyria":
        return generate_music(query, work_dir / "music", duration=total).path
    if options.music_provider == "acestep":
        # Local, and long enough to compose the whole edit rather than loop.
        return generate_music_acestep(query, work_dir / "music", duration=total).path
    return find_music(query, work_dir / "music", duration=total).path


_BEAT_SNAP_TOLERANCE = 0.45


def _scene_floor(item: _TimedScene, options: PromoOptions) -> float:
    """The shortest a scene can shrink to without crowding its narration."""
    floor = options.min_scene_seconds
    if item.vo is not None:
        floor = max(floor, item.vo.duration + 0.5)
    return floor


def _snap_to_beats(
    timed: list[_TimedScene],
    onsets: list[float],
    options: PromoOptions,
    video_duration: float,
) -> None:
    """Nudge each cut onto the nearest musical onset the narration allows.

    A cut lands mid-crossfade, so the snap target is the transition's midpoint.
    Moving a boundary trades duration between its two scenes; a move is skipped
    when it would crowd a voiceover line, dip under the minimum shot length, or
    run a source-footage scene off the end of the video.
    """
    for index in range(len(timed) - 1):
        _assign_montage_starts(timed, options)
        current, following = timed[index], timed[index + 1]
        transition = min(options.transition_seconds, current.duration / 2, following.duration / 2)
        cut = following.montage_start + transition / 2
        nearest = min(onsets, key=lambda onset: abs(onset - cut))
        delta = nearest - cut
        if not 0.02 <= abs(delta) <= _BEAT_SNAP_TOLERANCE:
            continue
        if current.duration + delta < _scene_floor(current, options):
            continue
        if following.duration - delta < _scene_floor(following, options):
            continue
        if (
            delta > 0
            and current.scene.asset is None
            and current.start + current.duration + delta > video_duration
        ):
            continue
        if (
            delta < 0
            and following.scene.asset is None
            and following.start + following.duration - delta > video_duration
        ):
            continue
        current.duration += delta
        following.duration -= delta
    _assign_montage_starts(timed, options)


def _collect_scene_audio(timed: list[_TimedScene], work_dir: Path) -> list[tuple[Path, float]]:
    """Each generated scene's own soundtrack, cued at its montage offset.

    Only kind="video" scenes carry one (Omni generates audio with the picture;
    a scene that fell back to its seed still has no cached clip and is skipped).
    """
    ambience: list[tuple[Path, float]] = []
    for index, item in enumerate(timed, start=1):
        asset = item.scene.asset
        if asset is None or asset.kind != "video" or asset.mute:
            continue
        clip = work_dir / "assets" / f"{index:02d}.mp4"
        if not clip.exists():
            continue
        try:
            if not ffmpeg.probe_has_audio(clip):
                continue
            track = ffmpeg.extract_scene_audio(
                clip,
                work_dir / "segments" / f"{index:02d}-ambience.wav",
                duration=item.duration,
            )
        except Exception as exc:
            print(
                f"[promo] Scene {index}: keeping the clip's own audio failed ({exc}); mixing without it.",
                file=sys.stderr,
            )
            continue
        ambience.append((track, item.montage_start))
    return ambience


def _resolve_vo_voice(options: PromoOptions, work_dir: Path) -> str | None:
    """Resolve `source:START[-END]` voices into a (denoised) reference clip.

    Cloning a native speaker straight from the footage keeps the narrator's accent
    matched to the source language. Make sure you have the speaker's permission
    before publishing a cloned voice.
    """
    voice = options.vo_voice
    if not voice or not voice.startswith("source:"):
        return voice
    if options.source is None:
        raise ValueError("source: voice cloning needs source footage; pass a voice name instead.")
    spec = voice.removeprefix("source:")
    start_text, _, end_text = spec.partition("-")
    try:
        start = float(start_text)
        end = float(end_text) if end_text else start + 15.0
    except ValueError as exc:
        raise ValueError(f"Invalid source voice reference: {voice}. Use source:START[-END].") from exc
    duration = min(max(3.0, end - start), 20.0)
    reference = ffmpeg.extract_clip_audio(
        options.source.expanduser().resolve(),
        work_dir / "voiceover" / "reference.wav",
        start=start,
        duration=duration,
    )
    try:
        from .audio import enhance_with_deepfilternet

        reference = enhance_with_deepfilternet(
            reference,
            work_dir / "voiceover" / "reference-clean.wav",
            work_dir=work_dir / "voiceover",
        )
    except Exception:
        pass
    return str(reference)


def _next_duration(timed: list[_TimedScene], index: int, options: PromoOptions) -> float:
    if index < len(timed) - 1:
        return timed[index + 1].duration
    return options.end_card_seconds if options.end_card else timed[index].duration


def _montage_timing(timed: list[_TimedScene], options: PromoOptions) -> tuple[float, float]:
    last = timed[-1]
    end_of_scenes = last.montage_start + last.duration
    if not options.end_card:
        return end_of_scenes, end_of_scenes
    transition = min(options.transition_seconds, last.duration / 2, options.end_card_seconds / 2)
    end_card_start = end_of_scenes - transition
    return end_card_start + options.end_card_seconds, end_card_start


def _write_timing(
    plan: PromoPlan,
    timed: list[_TimedScene],
    options: PromoOptions,
    total: float,
    end_card_start: float,
) -> Path:
    """Record where each scene actually lands in the finished film.

    A plan says what the scenes are; only the render knows when they play, since
    narration length decides duration and beat-sync moves the cuts. Without this,
    a note about "3:13" can't be traced back to the fragment, clip or prompt that
    made that second — which is the whole job of `clipcli review`.
    """
    scenes = []
    for index, item in enumerate(timed, start=1):
        asset = item.scene.asset
        scenes.append(
            {
                "index": index,
                "start": round(item.montage_start, 3),
                "end": round(item.montage_start + item.duration, 3),
                "duration": round(item.duration, 3),
                "asset_kind": asset.kind if asset else "source",
                # The file to open when this second of the film is wrong. For a
                # generated shot that is a prompt, so the seed still — the thing
                # actually approved — is named alongside it.
                "asset": asset.value if asset else str(options.source or ""),
                "asset_image": (asset.image if asset else None) or None,
                "vo": item.scene.vo,
                "key_message": item.scene.key_message,
                "footnote": item.scene.footnote,
            }
        )
    payload = {
        "title": plan.title,
        "video": "promo.mp4",
        "duration": round(total, 3),
        "end_card_start": round(end_card_start, 3) if options.end_card else None,
        "scenes": scenes,
    }
    path = options.output_dir / "promo-timing.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def _write_overlays(
    plan: PromoPlan,
    timed: list[_TimedScene],
    options: PromoOptions,
    total: float,
    end_card_start: float,
) -> Path:
    width, height = ffmpeg.montage_dimensions(options.mode)
    key_messages = [
        (
            item.montage_start + 0.30,
            item.montage_start + item.duration - 0.25,
            item.scene.key_message,
        )
        for item in timed
        if item.scene.key_message.strip()
    ]
    footnotes = [
        (
            item.montage_start + 0.30,
            item.montage_start + item.duration - 0.25,
            item.scene.footnote,
        )
        for item in timed
        if item.scene.footnote.strip()
    ]
    return write_promo_overlays(
        key_messages,
        options.output_dir / "work" / "promo-overlays.ass",
        width=width,
        height=height,
        title=plan.title,
        tagline=plan.tagline,
        end_start=end_card_start + 0.2 if options.end_card else None,
        end_end=total if options.end_card else None,
        footnotes=footnotes,
        caption_style=plan.caption_style,
        font=plan.caption_font,
    )


def _vo_lead(index: int, options: PromoOptions) -> float:
    return 0.45 if index == 0 else options.transition_seconds + 0.05
