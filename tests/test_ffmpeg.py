from pathlib import Path

from dataclasses import dataclass

from clipcli import ffmpeg
from clipcli.models import ClipPlan


@dataclass
class _Completed:
    """Stand-in for subprocess.CompletedProcess in ffmpeg.run fakes."""

    stdout: str = ""
    stderr: str = ""


def test_render_clip_builds_vertical_ffmpeg_command(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command
        captured["timeout"] = timeout

    monkeypatch.setattr(ffmpeg, "run", fake_run)
    plan = ClipPlan(
        title="Test Clip",
        start=12.5,
        end=42.5,
        summary="summary",
        hook="hook",
        caption="caption",
    )

    captions = tmp_path / "caption file.ass"
    ffmpeg.render_clip(Path("input.mp4"), plan, tmp_path / "clip.mp4", captions=captions)

    command = captured["command"]
    assert command[:5] == ["ffmpeg", "-y", "-ss", "12.500", "-i"]
    assert "-vf" in command
    video_filter = command[command.index("-vf") + 1]
    assert "crop=1080:1920" in video_filter
    assert "subtitles=filename=" in video_filter
    assert command[-1].endswith("clip.mp4")


def test_render_clip_with_broll_builds_filter_complex(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command
        captured["timeout"] = timeout

    monkeypatch.setattr(ffmpeg, "run", fake_run)
    plan = ClipPlan(
        title="Test Clip",
        start=10,
        end=40,
        summary="summary",
        hook="hook",
        caption="caption",
    )
    broll_path = tmp_path / "broll.mp4"
    broll_path.write_bytes(b"placeholder")
    captions = tmp_path / "captions.ass"

    ffmpeg.render_clip(
        Path("input.mp4"),
        plan,
        tmp_path / "clip.mp4",
        captions=captions,
        broll=[ffmpeg.BrollOverlay(path=broll_path, start=5, duration=3)],
    )

    command = captured["command"]
    assert "-filter_complex" in command
    filter_complex = command[command.index("-filter_complex") + 1]
    assert "[0:v]trim=duration=30.000" in filter_complex
    assert "[1:v]trim=duration=3.000" in filter_complex
    assert "overlay=0:0:enable='between(t,5.000,8.000)'" in filter_complex
    assert "fade=t=in" in filter_complex
    assert "fade=t=out" in filter_complex
    assert "subtitles=filename=" in filter_complex
    assert "-map" in command
    assert "0:a?" in command
    assert command[-1].endswith("clip.mp4")


def test_vertical_left_mode_anchors_crop_left(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    monkeypatch.setattr(ffmpeg, "run", fake_run)
    plan = ClipPlan(title="x", start=0, end=20, summary="x", hook="x", caption="x")

    ffmpeg.render_clip(Path("input.mp4"), plan, tmp_path / "clip.mp4", mode="vertical_left")

    video_filter = captured["command"][captured["command"].index("-vf") + 1]
    assert "crop=1080:1920:0:" in video_filter


def test_crop_x_overrides_vertical_anchor(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    monkeypatch.setattr(ffmpeg, "run", fake_run)
    plan = ClipPlan(title="x", start=0, end=20, summary="x", hook="x", caption="x")

    ffmpeg.render_clip(Path("input.mp4"), plan, tmp_path / "clip.mp4", crop_x=0.15)

    video_filter = captured["command"][captured["command"].index("-vf") + 1]
    assert "crop=1080:1920:(iw-1080)*0.1500:" in video_filter


def test_vertical_auto_uses_detected_crop_anchor(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    class Anchor:
        x = 0.2

    monkeypatch.setattr(ffmpeg, "run", fake_run)
    monkeypatch.setattr(ffmpeg, "detect_speaker_crop_x", lambda *args, **kwargs: Anchor())
    plan = ClipPlan(title="x", start=0, end=20, summary="x", hook="x", caption="x")

    ffmpeg.render_clip(Path("input.mp4"), plan, tmp_path / "clip.mp4", mode="vertical_auto")

    video_filter = captured["command"][captured["command"].index("-vf") + 1]
    assert "crop=1080:1920:(iw-1080)*0.2000:" in video_filter


def test_image_data_uri_encodes_jpeg(tmp_path: Path) -> None:
    path = tmp_path / "frame.jpg"
    path.write_bytes(b"abc")

    assert ffmpeg.image_data_uri(path) == "data:image/jpeg;base64,YWJj"


def test_extract_frame_can_crop_reference(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    ffmpeg.extract_frame(Path("input.mp4"), tmp_path / "frame.jpg", 21.0, crop_x=0.0)

    command = captured["command"]
    assert "-vf" in command
    assert "crop=ih*9/16:ih:(iw-ih*9/16)*0.0000:0,scale=720:1280" in command


def test_extract_clip_audio_builds_48k_wav_command(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    ffmpeg.extract_clip_audio(Path("input.mp4"), tmp_path / "clip.wav", start=12.5, duration=17.25)

    command = captured["command"]
    assert command[:5] == ["ffmpeg", "-y", "-ss", "12.500", "-i"]
    assert "-t" in command
    assert command[command.index("-t") + 1] == "17.250"
    assert command[command.index("-ar") + 1] == "48000"
    assert command[command.index("-c:a") + 1] == "pcm_s16le"


def test_extract_audio_accepts_custom_sample_rate(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    ffmpeg.extract_audio(Path("input.mp4"), tmp_path / "audio.wav", sample_rate=48000)

    assert captured["command"][captured["command"].index("-ar") + 1] == "48000"


def test_master_speech_audio_builds_processing_chain(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    ffmpeg.master_speech_audio(Path("input.wav"), tmp_path / "mastered.wav")

    command = captured["command"]
    audio_filter = command[command.index("-af") + 1]
    assert "highpass=f=70" in audio_filter
    assert "acompressor=" in audio_filter
    assert "loudnorm=I=-16" in audio_filter
    assert "alimiter=limit=0.95" in audio_filter


def test_replace_audio_copies_video_and_encodes_aac(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    ffmpeg.replace_audio(Path("video.mp4"), Path("audio.wav"), tmp_path / "output.mp4")

    command = captured["command"]
    assert command[command.index("-map") + 1] == "0:v:0"
    assert "1:a:0" in command
    assert command[command.index("-c:v") + 1] == "copy"
    assert command[command.index("-c:a") + 1] == "aac"


def test_mix_sound_bed_ducks_background_under_voice(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command
        captured["timeout"] = timeout

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    ffmpeg.mix_sound_bed(
        Path("video.mp4"),
        Path("sound.mp3"),
        tmp_path / "output.mp4",
        duration=30,
        volume=0.055,
    )

    command = captured["command"]
    assert "-stream_loop" in command
    assert command[command.index("-stream_loop") + 1] == "-1"
    filter_complex = command[command.index("-filter_complex") + 1]
    assert "sidechaincompress=" in filter_complex
    assert "volume=0.0550" in filter_complex
    assert "amix=inputs=2:duration=first" in filter_complex
    assert command[command.index("-c:v") + 1] == "copy"


def test_detect_black_bars_returns_a_crop_for_a_padded_frame(monkeypatch) -> None:
    def fake_run(command, timeout=None):
        if command[0] == "ffprobe":
            return _Completed(stdout="1920x1080\n")
        return _Completed(stderr="crop=1920:1072:0:4\ncrop=1920:1072:0:4\n")

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    assert ffmpeg.detect_black_bars(Path("generated.mp4")) == "crop=1920:1072:0:4"


def test_detect_black_bars_ignores_a_clean_frame(monkeypatch) -> None:
    def fake_run(command, timeout=None):
        if command[0] == "ffprobe":
            return _Completed(stdout="1920x1080\n")
        return _Completed(stderr="crop=1920:1080:0:0\n")

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    assert ffmpeg.detect_black_bars(Path("screen.mp4")) is None


def test_detect_black_bars_refuses_to_throw_away_picture(monkeypatch) -> None:
    def fake_run(command, timeout=None):
        if command[0] == "ffprobe":
            return _Completed(stdout="1920x1080\n")
        # A dark scene can make cropdetect propose a drastic crop; that's not a bar.
        return _Completed(stderr="crop=960:540:480:270\n")

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    assert ffmpeg.detect_black_bars(Path("dark.mp4")) is None


def test_detect_black_bars_survives_a_probe_failure(monkeypatch) -> None:
    def boom(command, timeout=None):
        raise ffmpeg.FfmpegError("no such file")

    monkeypatch.setattr(ffmpeg, "run", boom)

    assert ffmpeg.detect_black_bars(Path("missing.mp4")) is None


def test_render_video_segment_trims_detected_bars(monkeypatch, tmp_path: Path) -> None:
    captured = {}
    monkeypatch.setattr(ffmpeg, "run", lambda command, timeout=None: captured.update(command=command))
    monkeypatch.setattr(ffmpeg, "detect_black_bars", lambda clip, **kwargs: "crop=1920:1072:0:4")

    ffmpeg.render_video_segment(
        Path("generated.mp4"), tmp_path / "seg.mp4", duration=4.0, trim_bars=True
    )

    filters = captured["command"][captured["command"].index("-vf") + 1]
    # The bar crop must come first, before the frame is scaled to fill.
    assert filters.startswith("crop=1920:1072:0:4,")


def test_render_video_segment_skips_bar_detection_by_default(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ffmpeg, "run", lambda command, timeout=None: None)
    monkeypatch.setattr(
        ffmpeg, "detect_black_bars",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not probe unless asked")),
    )

    ffmpeg.render_video_segment(Path("screen.mp4"), tmp_path / "seg.mp4", duration=4.0)


def test_the_montage_always_lands_on_8_bit_4_2_0(tmp_path: Path, monkeypatch) -> None:
    """libass renders into yuva444p and x264 will encode that as High 4:4:4
    Predictive, which no common player decodes in hardware — the export then
    stutters and smears in QuickTime and reads as compression artefacts."""
    captured: dict = {}
    monkeypatch.setattr(ffmpeg, "run", lambda command, timeout=None: captured.update(command=command))
    monkeypatch.setattr(ffmpeg, "probe_duration", lambda path: 5.0)

    segments = []
    for index in range(2):
        segment = tmp_path / f"{index}.mp4"
        segment.write_bytes(b"x")
        segments.append(segment)

    ffmpeg.concat_montage(segments, tmp_path / "out.mp4", captions=tmp_path / "c.ass")

    filters = captured["command"][captured["command"].index("-filter_complex") + 1]
    assert "subtitles=" in filters
    assert filters.index("subtitles=") < filters.index("format=yuv420p")


def test_the_montage_lands_on_4_2_0_even_without_captions(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(ffmpeg, "run", lambda command, timeout=None: captured.update(command=command))
    monkeypatch.setattr(ffmpeg, "probe_duration", lambda path: 5.0)
    segment = tmp_path / "0.mp4"
    segment.write_bytes(b"x")

    ffmpeg.concat_montage([segment], tmp_path / "out.mp4")

    filters = captured["command"][captured["command"].index("-filter_complex") + 1]
    assert "format=yuv420p" in filters
