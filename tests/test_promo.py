import json
from pathlib import Path

import pytest

from clipcli import ffmpeg, promo
from clipcli.captions import write_promo_overlays
from clipcli.gemini import parse_promo_json
from clipcli.models import PromoScene
from clipcli.promo import PromoOptions, _montage_timing, _synthesize_and_time
from clipcli.tts import VoiceoverLine


def _raw_plan() -> dict:
    return {
        "title": "TechCare",
        "tagline": "La santé connectée pour tous",
        "language": "fr",
        "target_seconds": 30,
        "music_query": "uplifting corporate technology",
        "vo_style": "confident and warm",
        "scenes": [
            {"start": 5.0, "end": 9.0, "vo": "La santé se transforme.", "key_message": "SANTÉ CONNECTÉE"},
            {"start": 80.0, "end": 84.0, "vo": "Une plateforme pour tous.", "key_message": ""},
            {"start": 300.0, "end": 305.0, "voiceover": "Dès aujourd'hui.", "text": "DISPONIBLE MAINTENANT"},
        ],
    }


def test_parse_promo_json_normalizes_and_drops_out_of_range_scenes() -> None:
    raw = _raw_plan()
    raw["scenes"].append({"start": 500.0, "end": 520.0, "vo": "hors limites"})
    raw["scenes"].append({"start": 360.0, "end": 380.0, "vo": "léger dépassement"})

    plan = parse_promo_json(f"```json\n{json.dumps(raw)}\n```", video_duration=365.0)

    assert plan.title == "TechCare"
    assert plan.language == "fr"
    assert len(plan.scenes) == 4  # the hallucinated 500s scene is dropped
    assert plan.scenes[2].vo == "Dès aujourd'hui."
    assert plan.scenes[2].key_message == "DISPONIBLE MAINTENANT"
    assert plan.scenes[3].start == 360.0
    assert plan.scenes[3].end == 365.0  # overrun trimmed to the video end
    assert "transforme" in plan.voiceover_script


def test_parse_promo_json_rejects_empty_scenes() -> None:
    with pytest.raises(ValueError):
        parse_promo_json(json.dumps({"title": "x", "scenes": []}))


def test_synthesize_and_time_aligns_scene_durations_to_voiceover(monkeypatch, tmp_path: Path) -> None:
    plan = parse_promo_json(json.dumps(_raw_plan()), video_duration=365.0)

    def fake_synthesize(lines, output_dir, **kwargs):
        return [
            VoiceoverLine(text=text, path=tmp_path / f"vo-{index}.wav", duration=3.0 + index)
            for index, text in enumerate(lines)
        ]

    monkeypatch.setattr(promo, "synthesize_voiceover_lines", fake_synthesize)
    options = PromoOptions(source=Path("in.mp4"), output_dir=tmp_path, duration=15.0)

    timed = _synthesize_and_time(options, plan, tmp_path, video_duration=365.0)

    assert timed[0].duration == pytest.approx(3.7)
    assert timed[1].duration == pytest.approx(4.7)
    assert timed[2].duration == pytest.approx(5.7)
    assert timed[0].montage_start == 0.0
    assert timed[1].montage_start == pytest.approx(3.7 - 0.35)
    total, end_card_start = _montage_timing(timed, options)
    assert end_card_start == pytest.approx(timed[2].montage_start + 5.7 - 0.35)
    assert total == pytest.approx(end_card_start + options.end_card_seconds)


def test_synthesize_and_time_nudges_overlapping_shots_forward(monkeypatch, tmp_path: Path) -> None:
    raw = _raw_plan()
    raw["scenes"] = [
        {"start": 53.0, "end": 55.4, "vo": "Première phrase courte.", "key_message": ""},
        {"start": 54.8, "end": 58.5, "vo": "Deuxième phrase courte.", "key_message": ""},
        {"start": 200.0, "end": 204.0, "vo": "Très loin dans la vidéo.", "key_message": ""},
    ]
    plan = parse_promo_json(json.dumps(raw), video_duration=365.0)

    def fake_synthesize(lines, output_dir, **kwargs):
        return [
            VoiceoverLine(text=text, path=tmp_path / f"vo-{index}.wav", duration=4.0)
            for index, text in enumerate(lines)
        ]

    monkeypatch.setattr(promo, "synthesize_voiceover_lines", fake_synthesize)
    options = PromoOptions(source=Path("in.mp4"), output_dir=tmp_path, duration=15.0)

    timed = _synthesize_and_time(options, plan, tmp_path, video_duration=365.0)

    assert timed[0].start == 53.0
    assert timed[1].start == pytest.approx(53.0 + 4.7)  # nudged past the first shot
    assert timed[2].start == 200.0  # large jumps are intentional and untouched


def test_synthesize_and_time_fills_toward_target_with_fast_narration(monkeypatch, tmp_path: Path) -> None:
    plan = parse_promo_json(json.dumps(_raw_plan()), video_duration=365.0)

    def fake_synthesize(lines, output_dir, **kwargs):
        return [
            VoiceoverLine(text=text, path=tmp_path / f"vo-{index}.wav", duration=2.0)
            for index, text in enumerate(lines)
        ]

    monkeypatch.setattr(promo, "synthesize_voiceover_lines", fake_synthesize)
    options = PromoOptions(source=Path("in.mp4"), output_dir=tmp_path, duration=30.0)

    timed = _synthesize_and_time(options, plan, tmp_path, video_duration=365.0)

    # Base scene length would be 2.7s; the deficit pushes each up by the 1.5s cap.
    assert all(item.duration == pytest.approx(2.7 + 1.5) for item in timed)


def test_concat_montage_builds_xfade_chain(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    monkeypatch.setattr(ffmpeg, "run", fake_run)
    monkeypatch.setattr(ffmpeg, "probe_duration", lambda path: 4.0)

    segments = [tmp_path / "01.mp4", tmp_path / "02.mp4", tmp_path / "03.mp4"]
    captions = tmp_path / "overlays.ass"
    ffmpeg.concat_montage(segments, tmp_path / "out.mp4", captions=captions)

    command = captured["command"]
    filter_complex = command[command.index("-filter_complex") + 1]
    assert filter_complex.count("xfade=transition=fade") == 2
    assert "offset=3.650" in filter_complex
    assert "offset=7.300" in filter_complex
    assert "subtitles=filename=" in filter_complex
    assert "-an" in command


def test_mix_voiceover_music_builds_ducked_mix(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_run(command, timeout=None):
        captured["command"] = command

    monkeypatch.setattr(ffmpeg, "run", fake_run)

    ffmpeg.mix_voiceover_music(
        tmp_path / "silent.mp4",
        [(tmp_path / "vo-01.wav", 0.45), (tmp_path / "vo-02.wav", 4.1)],
        tmp_path / "promo.mp4",
        music=tmp_path / "bed.mp3",
        duration=30.0,
        music_volume=0.3,
    )

    command = captured["command"]
    filter_complex = command[command.index("-filter_complex") + 1]
    assert "adelay=450|450" in filter_complex
    assert "adelay=4100|4100" in filter_complex
    assert "sidechaincompress" in filter_complex
    assert "volume=0.3000" in filter_complex
    assert "silenceremove=start_periods=1" in filter_complex
    assert filter_complex.count("loudnorm") == 2  # voiceover and music bed
    assert "-stream_loop" in command


def test_mix_voiceover_music_requires_audio(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ffmpeg, "run", lambda command, timeout=None: None)
    with pytest.raises(ffmpeg.FfmpegError):
        ffmpeg.mix_voiceover_music(
            tmp_path / "silent.mp4",
            [],
            tmp_path / "promo.mp4",
            music=None,
            duration=30.0,
        )


def test_write_promo_overlays_emits_key_messages_and_end_card(tmp_path: Path) -> None:
    output = write_promo_overlays(
        [(0.3, 3.5, "Santé connectée"), (4.0, 7.0, "")],
        tmp_path / "overlays.ass",
        width=1920,
        height=1080,
        title="TechCare",
        tagline="La santé connectée pour tous",
        end_start=25.0,
        end_end=28.0,
    )

    content = output.read_text()
    assert "SANTÉ CONNECTÉE" in content
    assert content.count("Dialogue:") == 3
    assert "TECHCARE" in content
    assert "La santé connectée pour tous" in content
    assert "PlayResX: 1920" in content


def test_promo_scene_validates_bounds() -> None:
    with pytest.raises(ValueError):
        PromoScene(start=10.0, end=10.0)


def test_resolve_vo_voice_extracts_source_reference(monkeypatch, tmp_path: Path) -> None:
    from clipcli import ffmpeg as ffmpeg_module
    from clipcli.promo import _resolve_vo_voice

    captured = {}

    def fake_extract(source, output, *, start, duration, sample_rate=48000):
        captured["start"] = start
        captured["duration"] = duration
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"RIFF")
        return output

    monkeypatch.setattr(ffmpeg_module, "extract_clip_audio", fake_extract)
    options = PromoOptions(
        source=tmp_path / "in.mp4",
        output_dir=tmp_path,
        vo_voice="source:278.6-296",
    )

    voice = _resolve_vo_voice(options, tmp_path / "work")

    assert captured["start"] == 278.6
    assert captured["duration"] == pytest.approx(17.4)
    assert voice.endswith("reference.wav")


def test_resolve_vo_voice_passes_plain_values_through(tmp_path: Path) -> None:
    from clipcli.promo import _resolve_vo_voice

    options = PromoOptions(source=tmp_path / "in.mp4", output_dir=tmp_path, vo_voice="Charon")
    assert _resolve_vo_voice(options, tmp_path) == "Charon"
    options.vo_voice = None
    assert _resolve_vo_voice(options, tmp_path) is None


def test_mix_voiceover_music_layers_scene_ambience(monkeypatch, tmp_path: Path) -> None:
    captured = {}
    monkeypatch.setattr(ffmpeg, "run", lambda command, timeout=None: captured.update(command=command))

    ffmpeg.mix_voiceover_music(
        tmp_path / "silent.mp4",
        [(tmp_path / "vo-01.wav", 0.45)],
        tmp_path / "promo.mp4",
        music=tmp_path / "bed.mp3",
        duration=30.0,
        ambience=[(tmp_path / "01-ambience.wav", 0.0), (tmp_path / "03-ambience.wav", 8.2)],
        ambience_volume=0.18,
    )

    command = captured["command"]
    filter_complex = command[command.index("-filter_complex") + 1]
    # Inputs: 0 video, 1 voiceover, 2 music, then the ambience tracks.
    assert "[3:a]" in filter_complex and "[4:a]" in filter_complex
    assert "adelay=8200|8200" in filter_complex
    assert "volume=0.1800[amb]" in filter_complex
    # Music and ambience merge into one background so a single duck keeps VO on top.
    assert "[bed][amb]amix" in filter_complex
    assert "[bg][vokey]sidechaincompress" in filter_complex


def test_mix_voiceover_music_ducks_ambience_without_music(monkeypatch, tmp_path: Path) -> None:
    captured = {}
    monkeypatch.setattr(ffmpeg, "run", lambda command, timeout=None: captured.update(command=command))

    ffmpeg.mix_voiceover_music(
        tmp_path / "silent.mp4",
        [(tmp_path / "vo-01.wav", 0.45)],
        tmp_path / "promo.mp4",
        music=None,
        duration=20.0,
        ambience=[(tmp_path / "01-ambience.wav", 2.0)],
    )

    filter_complex = captured["command"][captured["command"].index("-filter_complex") + 1]
    assert "[2:a]" in filter_complex  # ambience directly after the voiceover input
    assert "[amb][vokey]sidechaincompress" in filter_complex


def test_compose_shot_prompt_layers_camera_lighting_style() -> None:
    from clipcli.models import PromoAsset
    from clipcli.promo import _compose_shot_prompt

    asset = PromoAsset(
        kind="video",
        value="a nurse checks a patient dashboard on a tablet",
        camera="slow push-in",
        lighting="soft window key",
        style="shallow depth of field",
    )

    prompt = _compose_shot_prompt(asset, "35mm prime, warm neutral grade")

    assert prompt == (
        "a nurse checks a patient dashboard on a tablet "
        "Camera: slow push-in. "
        "Lighting: soft window key. "
        "Style: shallow depth of field, 35mm prime, warm neutral grade."
    )


def test_compose_shot_prompt_without_grammar_is_the_plain_subject() -> None:
    from clipcli.models import PromoAsset
    from clipcli.promo import _compose_shot_prompt

    asset = PromoAsset(kind="video", value="slow cinematic push-in")

    assert _compose_shot_prompt(asset) == "slow cinematic push-in"


def _asset_timed(durations: list[float], vo_durations: list[float | None] | None = None):
    from clipcli.models import PromoAsset
    from clipcli.promo import _TimedScene

    vo_durations = vo_durations or [None] * len(durations)
    timed = []
    for duration, vo_duration in zip(durations, vo_durations):
        scene = PromoScene(start=0.0, end=1.0, asset=PromoAsset(kind="video", value="x"))
        vo = None
        if vo_duration is not None:
            vo = VoiceoverLine(text="t", path=Path("vo.wav"), duration=vo_duration)
        timed.append(_TimedScene(scene=scene, start=0.0, duration=duration, vo=vo))
    return timed


def test_snap_to_beats_moves_cut_onto_nearby_onset(tmp_path: Path) -> None:
    from clipcli.promo import _assign_montage_starts, _snap_to_beats

    options = PromoOptions(
        source=None, output_dir=tmp_path, transition_seconds=0.0, end_card=False
    )
    timed = _asset_timed([4.0, 4.0])
    _assign_montage_starts(timed, options)

    _snap_to_beats(timed, [4.3], options, video_duration=0.0)

    assert timed[0].duration == pytest.approx(4.3)
    assert timed[1].duration == pytest.approx(3.7)
    assert timed[1].montage_start == pytest.approx(4.3)


def test_snap_to_beats_skips_onsets_beyond_tolerance(tmp_path: Path) -> None:
    from clipcli.promo import _assign_montage_starts, _snap_to_beats

    options = PromoOptions(
        source=None, output_dir=tmp_path, transition_seconds=0.0, end_card=False
    )
    timed = _asset_timed([4.0, 4.0])
    _assign_montage_starts(timed, options)

    _snap_to_beats(timed, [5.0], options, video_duration=0.0)

    assert timed[0].duration == pytest.approx(4.0)
    assert timed[1].duration == pytest.approx(4.0)


def test_snap_to_beats_never_crowds_a_voiceover_line(tmp_path: Path) -> None:
    from clipcli.promo import _assign_montage_starts, _snap_to_beats

    options = PromoOptions(
        source=None, output_dir=tmp_path, transition_seconds=0.0, end_card=False
    )
    # Scene 2's narration runs 3.6s: shrinking it to 3.7s would leave less than
    # the 0.5s of air the floor guarantees, so the cut must stay put.
    timed = _asset_timed([4.0, 4.0], vo_durations=[None, 3.6])
    _assign_montage_starts(timed, options)

    _snap_to_beats(timed, [4.3], options, video_duration=0.0)

    assert timed[0].duration == pytest.approx(4.0)
    assert timed[1].duration == pytest.approx(4.0)


def test_collect_scene_audio_extracts_generated_scene_soundtracks(monkeypatch, tmp_path: Path) -> None:
    from clipcli.models import PromoAsset
    from clipcli.promo import _TimedScene, _collect_scene_audio

    work_dir = tmp_path / "work"
    (work_dir / "assets").mkdir(parents=True)
    (work_dir / "assets" / "01.mp4").write_bytes(b"MP4")
    (work_dir / "assets" / "03.mp4").write_bytes(b"MP4")

    video_scene = PromoScene(start=0.0, end=1.0, asset=PromoAsset(kind="video", value="x"))
    muted_scene = PromoScene(start=0.0, end=1.0, asset=PromoAsset(kind="video", value="x", mute=True))
    image_scene = PromoScene(start=0.0, end=1.0, asset=PromoAsset(kind="generate", value="x"))
    timed = [
        _TimedScene(scene=video_scene, start=0.0, duration=5.0, montage_start=0.0),
        _TimedScene(scene=image_scene, start=0.0, duration=4.0, montage_start=4.65),
        _TimedScene(scene=muted_scene, start=0.0, duration=4.0, montage_start=8.3),
    ]

    monkeypatch.setattr(promo.ffmpeg, "probe_has_audio", lambda path: True)
    extracted = []

    def fake_extract(clip, output, *, duration):
        extracted.append((clip, duration))
        return output

    monkeypatch.setattr(promo.ffmpeg, "extract_scene_audio", fake_extract)

    ambience = _collect_scene_audio(timed, work_dir)

    # Only the unmuted video scene contributes; the still and the muted scene don't.
    assert extracted == [(work_dir / "assets" / "01.mp4", 5.0)]
    assert ambience == [(work_dir / "segments" / "01-ambience.wav", 0.0)]


def test_caption_style_none_drops_key_messages_but_keeps_the_small_print(tmp_path: Path) -> None:
    """A film whose shots carry their own titles doesn't want a plate repeating
    them — but a disclaimer says something the picture doesn't, so it stays."""
    overlay = write_promo_overlays(
        [(0.0, 3.0, "care continues between visits")],
        tmp_path / "overlays.ass",
        width=1920,
        height=1080,
        caption_style="none",
        footnotes=[(0.0, 3.0, "Illustrative future-state workflow.")],
    )
    text = overlay.read_text()

    assert "CARE CONTINUES" not in text
    assert "Illustrative future-state workflow." in text


def test_the_caption_font_comes_from_the_plan(tmp_path: Path) -> None:
    """Captions in Arial over a film set in its own face read as a second design
    system pasted on top."""
    overlay = write_promo_overlays(
        [(0.0, 3.0, "one message")],
        tmp_path / "overlays.ass",
        width=1920,
        height=1080,
        font="Helvetica Neue",
    )
    text = overlay.read_text()

    assert "Style: Key,Helvetica Neue," in text
    assert "Style: Note,Helvetica Neue," in text
    assert "Arial" not in text
