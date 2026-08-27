from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from . import __version__
from .assets import DEFAULT_IMAGE_MODEL, generate_image
from .gemini import DEFAULT_GEMINI_MODEL, parse_plan_json, plan_clips_with_gemini
from .capture import capture_shots
from .review import DEFAULT_WHISPER_MODEL, ReviewError
from .review import serve as serve_review
from .motion import MotionUnavailable
from .motion import render_scene as render_motion_scene
from .gemma import DEFAULT_GEMMA_MODEL, plan_clips_with_gemma
from .models import (
    MusicProvider,
    OutputMode,
    PlannerBackend,
    RenderStyle,
    SoundIntensity,
    SoundSource,
    VideoProvider,
)
from .pipeline import GenerateOptions, generate
from .promo import PromoOptions, generate_promo
from .transcribe import load_transcript, save_transcript
from .tts import DEFAULT_TTS_MODEL, VoiceoverProvider

app = typer.Typer(
    help="CLI-first AI video clipping with ffmpeg, WhisperX, Gemini or local Gemma 4 (MLX), and SeedDance.",
    invoke_without_command=True,
)
console = Console()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", help="Show version and exit.", is_eager=True),
    ] = False,
    env_file: Annotated[Path | None, typer.Option("--env-file", help="Load environment variables from a file.")] = None,
) -> None:
    if env_file:
        load_dotenv(env_file)
    else:
        load_dotenv(".env.local")
        load_dotenv(".env", override=False)
    if version:
        console.print(f"clipcli {__version__}")
        raise typer.Exit()


@app.command("generate")
def generate_clips(
    source: Annotated[Path, typer.Argument(help="Input video file.")],
    output_dir: Annotated[Path, typer.Option("--out", "-o", help="Output directory.")] = Path("outputs"),
    clips: Annotated[int, typer.Option("--clips", "-n", min=1, max=20, help="Number of clips to produce.")] = 3,
    min_seconds: Annotated[int, typer.Option("--min-seconds", min=5, help="Minimum clip duration.")] = 15,
    max_seconds: Annotated[int, typer.Option("--max-seconds", min=10, help="Maximum clip duration.")] = 60,
    mode: Annotated[OutputMode, typer.Option("--mode", help="Render mode: vertical, vertical_auto, vertical_left, vertical_right, or original.")] = "vertical_auto",
    crop_x: Annotated[float | None, typer.Option("--crop-x", min=0.0, max=1.0, help="Custom horizontal crop anchor for vertical modes: 0=left, 0.5=center, 1=right.")] = None,
    render_style: Annotated[RenderStyle, typer.Option("--render-style", help="Visual style: viral or clean.")] = "viral",
    transcript: Annotated[Path | None, typer.Option("--transcript", help="Reuse an existing transcript JSON.")] = None,
    plan: Annotated[Path | None, typer.Option("--plan", help="Reuse an existing clip plan JSON.")] = None,
    planner: Annotated[PlannerBackend, typer.Option("--planner", help="Planning backend: gemini (cloud) or gemma (local multimodal on MLX).")] = "gemini",
    gemini_model: Annotated[str, typer.Option("--gemini-model", help="Gemini model for clip planning.")] = DEFAULT_GEMINI_MODEL,
    gemma_model: Annotated[str, typer.Option("--gemma-model", help="Local MLX model for --planner gemma.")] = DEFAULT_GEMMA_MODEL,
    whisper_model: Annotated[str, typer.Option("--whisper-model", help="WhisperX model name.")] = "large-v3",
    device: Annotated[str, typer.Option("--device", help="WhisperX device: cpu, cuda, or auto. MPS is not supported by WhisperX/faster-whisper.")] = "cpu",
    compute_type: Annotated[str, typer.Option("--compute-type", help="WhisperX compute type.")] = "int8",
    batch_size: Annotated[int, typer.Option("--batch-size", min=1, help="WhisperX batch size.")] = 8,
    language: Annotated[str | None, typer.Option("--language", help="Optional language hint.")] = None,
    diarize: Annotated[bool, typer.Option("--diarize", help="Enable WhisperX diarization.")] = False,
    hf_token: Annotated[str | None, typer.Option("--hf-token", help="Hugging Face token for diarization.")] = None,
    broll: Annotated[bool, typer.Option("--broll", help="Generate SeedDance 2.0 b-roll assets from plan prompts.")] = False,
    broll_reference: Annotated[str, typer.Option("--broll-reference", help="B-roll reference mode: source-frame, source-frame-left/center/right, source-frame:0.12, or none.")] = "source-frame",
    enhance_audio: Annotated[bool, typer.Option("--enhance-audio", help="Denoise with DeepFilterNet, then normalize/compress/limit speech audio.")] = False,
    sound_search: Annotated[bool, typer.Option("--sound-search", help="Search and mix a licensed low-volume sound bed under the speech.")] = False,
    sound_query: Annotated[str | None, typer.Option("--sound-query", help="Override the generated sound search query.")] = None,
    sound_source: Annotated[SoundSource, typer.Option("--sound-source", help="Sound search source. Currently supports: freesound.")] = "freesound",
    sound_intensity: Annotated[SoundIntensity, typer.Option("--sound-intensity", help="Background sound level: low, medium, or high.")] = "low",
    no_captions: Annotated[bool, typer.Option("--no-captions", help="Disable burned-in ASS captions.")] = False,
    no_render: Annotated[bool, typer.Option("--no-render", help="Write transcript/plan only.")] = False,
) -> None:
    """Run the full generate pipeline."""
    result = generate(
        GenerateOptions(
            source=source,
            output_dir=output_dir,
            clips=clips,
            min_seconds=min_seconds,
            max_seconds=max_seconds,
            mode=mode,
            crop_x=crop_x,
            render_style=render_style,
            planner=planner,
            gemini_model=gemini_model,
            gemma_model=gemma_model,
            transcript_path=transcript,
            plan_path=plan,
            whisper_model=whisper_model,
            device=device,
            compute_type=compute_type,
            batch_size=batch_size,
            language=language,
            hf_token=hf_token or os.environ.get("HUGGING_FACE_TOKEN"),
            diarize=diarize,
            generate_broll=broll,
            broll_reference=broll_reference,
            enhance_audio=enhance_audio,
            sound_search=sound_search,
            sound_query=sound_query,
            sound_source=sound_source,
            sound_intensity=sound_intensity,
            render=not no_render,
            captions=not no_captions,
        )
    )
    _print_result(result.transcript, result.plan, result.clips, result.broll, result.sounds)


@app.command("promo")
def promo(
    source: Annotated[Path, typer.Argument(help="Input video file.")],
    output_dir: Annotated[Path, typer.Option("--out", "-o", help="Output directory.")] = Path("outputs/promo"),
    duration: Annotated[float, typer.Option("--duration", "-d", min=10, max=120, help="Target montage duration in seconds.")] = 30.0,
    scenes: Annotated[int, typer.Option("--scenes", min=3, max=12, help="Approximate number of montage scenes.")] = 6,
    mode: Annotated[OutputMode, typer.Option("--mode", help="Frame: original (16:9) or a vertical mode.")] = "original",
    crop_x: Annotated[float | None, typer.Option("--crop-x", min=0.0, max=1.0, help="Horizontal crop anchor for vertical modes.")] = None,
    render_style: Annotated[RenderStyle, typer.Option("--render-style", help="Visual style: viral or clean.")] = "viral",
    language: Annotated[str | None, typer.Option("--language", help="Voiceover/key-message language (defaults to the source language).")] = None,
    transcript: Annotated[Path | None, typer.Option("--transcript", help="Optional transcript JSON to ground the plan.")] = None,
    plan: Annotated[Path | None, typer.Option("--plan", help="Reuse an existing promo plan JSON.")] = None,
    doc: Annotated[Path | None, typer.Option("--doc", help="Production document (.docx/.md/.txt, e.g. a run of show) to ground names, partners, and messaging; embedded images become scene assets.")] = None,
    planner: Annotated[PlannerBackend, typer.Option("--planner", help="Planning backend: gemini (cloud) or gemma (local multimodal on MLX).")] = "gemini",
    gemini_model: Annotated[str, typer.Option("--gemini-model", help="Gemini model for promo planning.")] = DEFAULT_GEMINI_MODEL,
    gemma_model: Annotated[str, typer.Option("--gemma-model", help="Local MLX model for --planner gemma.")] = DEFAULT_GEMMA_MODEL,
    no_video_planning: Annotated[bool, typer.Option("--no-video-planning", help="Plan from the transcript only; skip the video proxy upload.")] = False,
    analyze_source: Annotated[bool, typer.Option("--analyze", help="Build (and cache) a shot map of the source first — shot boundaries, per-shot descriptions, visual scores — and ground planning on it.")] = False,
    vo_provider: Annotated[VoiceoverProvider, typer.Option("--vo-provider", help="Voiceover provider: chatterbox (local Hugging Face), gemini, or say (macOS).")] = "gemini",
    vo_voice: Annotated[str | None, typer.Option("--vo-voice", help="Voice name (gemini/say); for chatterbox: a reference audio file to clone, or source:START[-END] to clone a speaker from the input video.")] = None,
    vo_exaggeration: Annotated[float, typer.Option("--vo-exaggeration", min=0.0, max=2.0, help="Chatterbox emotion intensity: 0.3 calm, 0.5 neutral, 0.7+ energetic.")] = 0.5,
    vo_pace: Annotated[float | None, typer.Option("--vo-pace", min=90, max=200, help="Target narration pace in words per minute; retimes takes that drift off it.")] = None,
    tts_model: Annotated[str, typer.Option("--tts-model", help="Gemini TTS model.")] = DEFAULT_TTS_MODEL,
    no_music: Annotated[bool, typer.Option("--no-music", help="Skip the music bed.")] = False,
    music_query: Annotated[str | None, typer.Option("--music-query", help="Override the planned music query.")] = None,
    music_file: Annotated[Path | None, typer.Option("--music-file", help="Use a local music file instead of generating or searching.")] = None,
    music_volume: Annotated[float, typer.Option("--music-volume", min=0.0, max=1.0, help="Music bed volume before ducking (applied after loudness normalization).")] = 0.45,
    video_provider: Annotated[VideoProvider, typer.Option("--video-provider", help="Engine for generated video scenes: omni (Gemini) or seedance (fal/Ark).")] = "omni",
    music_provider: Annotated[MusicProvider, typer.Option("--music-provider", help="Music bed: lyria (generate with Gemini), acestep (generate locally, composed at the length of the edit), or freesound (search licensed tracks).")] = "lyria",
    no_scene_audio: Annotated[bool, typer.Option("--no-scene-audio", help="Drop generated scenes' own soundtracks instead of mixing them under the narration.")] = False,
    scene_audio_volume: Annotated[float, typer.Option("--scene-audio-volume", min=0.0, max=1.0, help="Level of each generated scene's own soundtrack (after loudness matching, before ducking).")] = 0.18,
    no_beat_sync: Annotated[bool, typer.Option("--no-beat-sync", help="Keep cuts where the narration puts them instead of snapping them to the music's beats.")] = False,

    no_end_card: Annotated[bool, typer.Option("--no-end-card", help="Skip the title/tagline end card.")] = False,
) -> None:
    """Generate a short marketing montage: multi-shot edit, voiceover, key messages, music."""
    result = generate_promo(
        PromoOptions(
            source=source,
            output_dir=output_dir,
            duration=duration,
            scenes=scenes,
            mode=mode,
            crop_x=crop_x,
            render_style=render_style,
            language=language,
            planner=planner,
            gemini_model=gemini_model,
            gemma_model=gemma_model,
            transcript_path=transcript,
            plan_path=plan,
            document_path=doc,
            video_planning=not no_video_planning,
            analyze=analyze_source,
            vo_provider=vo_provider,
            vo_voice=vo_voice,
            vo_exaggeration=vo_exaggeration,
            vo_pace=vo_pace,
            tts_model=tts_model,
            music=not no_music,
            music_query=music_query,
            music_file=music_file,
            music_volume=music_volume,
            video_provider=video_provider,
            music_provider=music_provider,
            scene_audio=not no_scene_audio,
            scene_audio_volume=scene_audio_volume,
            beat_sync=not no_beat_sync,
            end_card=not no_end_card,
        )
    )
    table = Table(title=f"Promo ({result.duration:.1f}s)")
    table.add_column("Type")
    table.add_column("Path")
    table.add_row("plan", str(result.plan))
    table.add_row("video", str(result.video))
    for vo_path in result.voiceover:
        table.add_row("voiceover", str(vo_path))
    if result.music:
        table.add_row("music", str(result.music))
    console.print(table)


@app.command("storyboard")
def storyboard(
    plan_path: Annotated[Path, typer.Argument(metavar="PLAN", help="Promo plan JSON where every scene carries its own asset.")],
    output_dir: Annotated[Path, typer.Option("--out", "-o", help="Output directory.")] = Path("outputs/storyboard"),
    duration: Annotated[float, typer.Option("--duration", "-d", min=10, max=3600, help="Target duration; scenes stretch toward it when narration runs short. A storyboard is as long as its narration — this is a floor, not a cap.")] = 75.0,
    mode: Annotated[OutputMode, typer.Option("--mode", help="Frame: original (16:9) or a vertical mode.")] = "original",
    render_style: Annotated[RenderStyle, typer.Option("--render-style", help="Visual style: viral or clean.")] = "clean",
    language: Annotated[str | None, typer.Option("--language", help="Voiceover language (defaults to the plan's).")] = None,
    vo_provider: Annotated[VoiceoverProvider, typer.Option("--vo-provider", help="Voiceover provider: gemini, chatterbox (local), or say (macOS).")] = "gemini",
    vo_voice: Annotated[str | None, typer.Option("--vo-voice", help="Voice name for the chosen provider.")] = None,
    vo_pace: Annotated[float | None, typer.Option("--vo-pace", min=90, max=200, help="Target narration pace in words per minute; retimes takes that drift off it.")] = None,
    tts_model: Annotated[str, typer.Option("--tts-model", help="Gemini TTS model.")] = DEFAULT_TTS_MODEL,
    no_music: Annotated[bool, typer.Option("--no-music", help="Skip the music bed.")] = False,
    music_query: Annotated[str | None, typer.Option("--music-query", help="Override the planned music search query.")] = None,
    music_file: Annotated[Path | None, typer.Option("--music-file", help="Use a local music file instead of searching.")] = None,
    music_volume: Annotated[float, typer.Option("--music-volume", min=0.0, max=1.0, help="Music bed volume before ducking.")] = 0.50,
    video_provider: Annotated[VideoProvider, typer.Option("--video-provider", help="Engine for generated video scenes: omni (Gemini) or seedance (fal/Ark).")] = "omni",
    music_provider: Annotated[MusicProvider, typer.Option("--music-provider", help="Music bed: lyria (generate with Gemini), acestep (generate locally, composed at the length of the edit), or freesound (search licensed tracks).")] = "lyria",
    no_scene_audio: Annotated[bool, typer.Option("--no-scene-audio", help="Drop generated scenes' own soundtracks instead of mixing them under the narration.")] = False,
    scene_audio_volume: Annotated[float, typer.Option("--scene-audio-volume", min=0.0, max=1.0, help="Level of each generated scene's own soundtrack (after loudness matching, before ducking).")] = 0.18,
    no_beat_sync: Annotated[bool, typer.Option("--no-beat-sync", help="Keep cuts where the narration puts them instead of snapping them to the music's beats.")] = False,

    max_scene_seconds: Annotated[float, typer.Option("--max-scene-seconds", min=2.0, help="Longest a single shot may run.")] = 12.0,
    no_end_card: Annotated[bool, typer.Option("--no-end-card", help="Skip the title/tagline end card.")] = False,
) -> None:
    """Build a video from a storyboard alone — no source footage, every scene an asset.

    Scene assets may be local screen recordings (kind "clip"), local or fetched
    stills, Nano Banana generations, or SeedDance shots.
    """
    result = generate_promo(
        PromoOptions(
            source=None,
            output_dir=output_dir,
            duration=duration,
            mode=mode,
            render_style=render_style,
            language=language,
            plan_path=plan_path,
            vo_provider=vo_provider,
            vo_voice=vo_voice,
            vo_pace=vo_pace,
            tts_model=tts_model,
            music=not no_music,
            music_query=music_query,
            music_file=music_file,
            music_volume=music_volume,
            video_provider=video_provider,
            music_provider=music_provider,
            scene_audio=not no_scene_audio,
            scene_audio_volume=scene_audio_volume,
            beat_sync=not no_beat_sync,
            max_scene_seconds=max_scene_seconds,
            end_card=not no_end_card,
        )
    )
    table = Table(title=f"Storyboard ({result.duration:.1f}s)")
    table.add_column("Type")
    table.add_column("Path")
    table.add_row("plan", str(result.plan))
    table.add_row("video", str(result.video))
    for vo_path in result.voiceover:
        table.add_row("voiceover", str(vo_path))
    if result.music:
        table.add_row("music", str(result.music))
    console.print(table)


@app.command("analyze")
def analyze(
    video: Annotated[Path, typer.Argument(help="Video to analyze.")],
    output_dir: Annotated[Path, typer.Option("--out", "-o", help="Output directory (analysis.json plus the carrier frames).")] = Path("outputs/analysis"),
    frames: Annotated[int, typer.Option("--frames", min=4, max=128, help="Carrier-frame budget uploaded for review; redundant frames are evicted first.")] = 32,
    transcript: Annotated[Path | None, typer.Option("--transcript", help="Transcript JSON to ground the shot descriptions.")] = None,
    model: Annotated[str, typer.Option("--model", help="Gemini model for the review pass.")] = DEFAULT_GEMINI_MODEL,
    force: Annotated[bool, typer.Option("--force", help="Re-analyze even when a cached analysis.json exists.")] = False,
) -> None:
    """Understand the footage: shot boundaries, per-shot descriptions, visual scores.

    Local shot detection picks one representative "carrier" frame per stretch of
    footage (VideoScan-style: over budget, the frame most similar to a retained
    neighbour is evicted first), and one Gemini pass over the survivors returns
    a factual shot map. Cached as analysis.json; `promo --analyze` builds the
    same map into its work dir and grounds its planning on it.
    """
    from .analyze import analyze_video

    source = video.expanduser().resolve()
    if not source.exists():
        raise typer.BadParameter(f"Video not found: {source}")
    loaded = load_transcript(transcript) if transcript else None
    result = analyze_video(
        source, output_dir, transcript=loaded, model=model, budget=frames, force=force
    )
    if result.summary:
        console.print(result.summary)
    if result.topics:
        console.print(f"[dim]Topics: {', '.join(result.topics)}[/dim]")
    table = Table(title=f"Shots ({len(result.shots)}, {result.duration:.0f}s)")
    table.add_column("Range")
    table.add_column("Visual")
    table.add_column("Description")
    for shot in result.shots:
        description = shot.description
        if shot.on_screen_text:
            description += f' [dim]("{shot.on_screen_text}")[/dim]'
        table.add_row(f"{shot.start:.1f}-{shot.end:.1f}s", f"{shot.visual_score}/5", description)
    console.print(table)
    console.print(f"Wrote {output_dir / 'analysis.json'}")


@app.command("still")
def still(
    prompt: Annotated[str, typer.Argument(help="What to draw. Describe the frame, not the motion.")],
    output: Annotated[Path, typer.Option("--out", "-o", help="Where to write the still.")] = Path("still.png"),
    aspect_ratio: Annotated[str, typer.Option("--aspect", help="Frame shape: 16:9, 9:16, 1:1.")] = "16:9",
    model: Annotated[str, typer.Option("--model", help="Image model.")] = DEFAULT_IMAGE_MODEL,
    reference: Annotated[list[Path], typer.Option("--reference", "-r", help="Image handed to the model alongside the prompt — a screenshot to put on a monitor, a still to keep a face consistent. Repeatable.")] = [],
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Generate one still with Nano Banana.

    Storyboard scenes reference stills two ways: a `generate` asset holds the
    prompt and clipcli draws it at render time, or a `video` asset points `image`
    at a file on disk and the motion engine animates that exact frame. The second
    is what you want for anything a client approves, and it needs the file to
    exist first — that is what this command is for.
    """
    if output.exists() and not force:
        console.print(f"[yellow]{output} already exists; pass --force to replace it.[/yellow]")
        raise typer.Exit(1)
    generate_image(prompt, output, model=model, aspect_ratio=aspect_ratio, references=reference)
    # The image models answer in whatever container they like, so a file named
    # .png is often a JPEG. Everything downstream sniffs content rather than
    # trusting the suffix, but say what actually landed rather than imply PNG.
    console.print(f"Wrote {output} ({_describe_image(output)})")


@app.command("review")
def review_video(
    video: Annotated[Path, typer.Argument(help="The cut to review — usually out/video/promo.mp4.")],
    port: Annotated[int, typer.Option("--port", help="Local port for the player.")] = 8731,
    output_dir: Annotated[Path | None, typer.Option("--out", "-o", help="Where feedback lands (default: feedback/ beside the video).")] = None,
    model: Annotated[str, typer.Option("--model", help="WhisperX model for the spoken notes.")] = DEFAULT_WHISPER_MODEL,
    language: Annotated[str | None, typer.Option("--language", help="Force the note language (e.g. fr) instead of detecting it.")] = None,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Don't open a browser window.")] = False,
) -> None:
    """Watch a cut and record spoken notes against it.

    Space pauses the film and records; space again transcribes it and files the
    note with its timecode, the frame on screen, and — via the render's timing
    manifest — the scene and the asset that made it. What comes out is a work
    list grouped by scene, not a page of comments someone has to place.
    """
    try:
        serve_review(
            video,
            port=port,
            out_dir=output_dir,
            model=model,
            language=language,
            open_browser=not no_browser,
        )
    except ReviewError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc


@app.command("capture")
def capture_screens(
    shot_list: Annotated[Path, typer.Argument(help="JSON shot list: base URL, fixtures, and the shots to record.")],
    output_dir: Annotated[Path, typer.Option("--out", "-o", help="Where the clips and manifest land.")] = Path("out/screens"),
    only: Annotated[list[str], typer.Option("--only", help="Record just this shot; repeatable.")] = [],
) -> None:
    """Record a running web app as film footage.

    The product scenes of a demo are most convincing when they are the product:
    real routes, real chrome, a cursor that moves like a hand. The app needs to
    be serving, and the shot list says how to answer its API.
    """
    try:
        results = capture_shots(shot_list, output_dir, only=list(only) or None)
    except MotionUnavailable as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    for result in results:
        console.print(f"  {result.name}: {result.duration:.1f}s -> {result.file}")
    console.print(f"Recorded {len(results)} shot(s); manifest at {output_dir / 'shots.json'}")


@app.command("motion")
def motion_scene(
    fragment: Annotated[Path, typer.Argument(help="HTML scene fragment — usually one <div class=\"stage\">.")],
    output: Annotated[Path, typer.Option("--out", "-o", help="Where to write the clip.")] = Path("motion.mp4"),
    seconds: Annotated[float, typer.Option("--seconds", "-s", min=0.5, help="How long the scene plays.")] = 10.0,
    css: Annotated[list[Path], typer.Option("--css", help="Project stylesheet layered over the motion kit; repeatable.")] = [],
    keep_document: Annotated[bool, typer.Option("--keep-document", help="Leave the wrapped HTML beside the fragment, to open in a browser.")] = False,
) -> None:
    """Render one built scene — a diagram, a flow, a mockup — to video.

    The film's storyboard renders these itself: a `motion` asset points at a
    fragment and clipcli records it while assembling. This command is for
    authoring, where re-recording one scene beats rebuilding the montage to see
    whether the timing lands.
    """
    try:
        clip = render_motion_scene(fragment, output, seconds=seconds, css=css)
    except MotionUnavailable as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"Wrote {clip} ({seconds:.1f}s)")


@app.command()
def plan(
    transcript: Annotated[Path, typer.Argument(help="Transcript JSON from WhisperX or clipcli.")],
    output: Annotated[Path, typer.Option("--out", "-o", help="Plan output path.")] = Path("plan.json"),
    clips: Annotated[int, typer.Option("--clips", "-n", min=1, max=20)] = 3,
    min_seconds: Annotated[int, typer.Option("--min-seconds", min=5)] = 15,
    max_seconds: Annotated[int, typer.Option("--max-seconds", min=10)] = 60,
    planner: Annotated[PlannerBackend, typer.Option("--planner", help="Planning backend: gemini (cloud) or gemma (local multimodal on MLX).")] = "gemini",
    gemini_model: Annotated[str, typer.Option("--gemini-model")] = DEFAULT_GEMINI_MODEL,
    gemma_model: Annotated[str, typer.Option("--gemma-model")] = DEFAULT_GEMMA_MODEL,
    source: Annotated[Path | None, typer.Option("--source", help="Source video/audio for gemma audio grounding.")] = None,
) -> None:
    """Ask Gemini (cloud) or Gemma 4 (local MLX) to select and score clips from a transcript."""
    transcript_obj = load_transcript(transcript)
    if planner == "gemma":
        result = plan_clips_with_gemma(
            transcript_obj,
            clips=clips,
            min_seconds=min_seconds,
            max_seconds=max_seconds,
            model=gemma_model,
            source=source,
        )
    else:
        result = plan_clips_with_gemini(
            transcript_obj,
            clips=clips,
            min_seconds=min_seconds,
            max_seconds=max_seconds,
            model=gemini_model,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result.model_dump_json(indent=2))
    console.print(f"Wrote {len(result.clips)} planned clips to {output}")


@app.command()
def normalize_transcript(
    input_path: Annotated[Path, typer.Argument(help="WhisperX JSON transcript.")],
    output: Annotated[Path, typer.Option("--out", "-o", help="Normalized transcript path.")] = Path("transcript.json"),
) -> None:
    """Normalize WhisperX JSON into clipcli's transcript format."""
    transcript = load_transcript(input_path)
    save_transcript(transcript, output)
    console.print(f"Wrote {len(transcript.segments)} transcript segments to {output}")


@app.command()
def validate_plan(
    input_path: Annotated[Path, typer.Argument(help="Raw Gemini JSON response or plan JSON.")],
    output: Annotated[Path | None, typer.Option("--out", "-o", help="Optional normalized plan path.")] = None,
) -> None:
    """Validate and normalize a Gemini clip plan without calling the API."""
    result = parse_plan_json(input_path.read_text())
    table = Table(title="Clip Plan")
    table.add_column("#", justify="right")
    table.add_column("Title")
    table.add_column("Start")
    table.add_column("End")
    table.add_column("Score")
    for index, clip in enumerate(result.clips, start=1):
        table.add_row(str(index), clip.title, f"{clip.start:.1f}", f"{clip.end:.1f}", str(clip.virality.total_score))
    console.print(table)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(result.model_dump_json(indent=2))
        console.print(f"Wrote normalized plan to {output}")


def _describe_image(path: Path) -> str:
    """Report the real container and size of a written image."""
    head = path.read_bytes()[:12]
    if head.startswith(b"\x89PNG"):
        kind = "PNG"
    elif head.startswith(b"\xff\xd8"):
        kind = "JPEG"
    elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        kind = "WebP"
    else:
        kind = "unknown format"
    try:
        from .ffmpeg import probe_dimensions

        size = probe_dimensions(path)
    except Exception:
        size = None
    return f"{kind}, {size[0]}x{size[1]}" if size else kind


def _print_result(
    transcript: Path,
    plan: Path,
    clips: list[Path],
    broll: list[Path],
    sounds: list[Path],
) -> None:
    table = Table(title="Generated Assets")
    table.add_column("Type")
    table.add_column("Path")
    table.add_row("transcript", str(transcript))
    table.add_row("plan", str(plan))
    for clip in clips:
        table.add_row("clip", str(clip))
    for asset in broll:
        table.add_row("broll", str(asset))
    for asset in sounds:
        table.add_row("sound", str(asset))
    console.print(table)
