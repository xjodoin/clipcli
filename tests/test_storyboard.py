"""Sourceless storyboard builds: no footage, every scene an asset."""

import json
from pathlib import Path

import pytest

from clipcli import ffmpeg, promo
from clipcli.captions import write_promo_overlays
from clipcli.gemini import parse_promo_json
from clipcli.models import PromoScene
from clipcli.promo import PromoOptions, _render_scene_segment, _TimedScene, generate_promo


def _plan(**overrides) -> dict:
    plan = {
        "title": "TAKECARE Connect",
        "tagline": "Between visits.",
        "language": "en",
        "caption_style": "box",
        "scenes": [
            {
                "vo": "Care continues.",
                "key_message": "ONE ORGANIZED VIEW",
                "footnote": "Clinical decisions remain with the treating professional.",
                "asset": {"kind": "clip", "value": "screens/dashboard.mp4", "start": 1.5},
            },
            {
                "duration_hint": 3.0,
                "asset": {"kind": "generate", "value": "a clinic"},
            },
        ],
    }
    plan.update(overrides)
    return plan


def test_scene_omits_source_range_when_it_carries_an_asset() -> None:
    plan = parse_promo_json(json.dumps(_plan()), video_duration=None)

    assert plan.caption_style == "box"
    assert plan.scenes[0].asset.kind == "clip"
    assert plan.scenes[0].asset.start == 1.5
    assert plan.scenes[0].asset.speed == 1.0
    assert plan.scenes[0].footnote.startswith("Clinical decisions")


def test_generate_promo_rejects_a_sourceless_plan_with_a_footage_scene(tmp_path: Path) -> None:
    raw = _plan()
    raw["scenes"].append({"start": 2.0, "end": 6.0, "vo": "needs footage"})
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(raw))

    with pytest.raises(ValueError, match="every scene needs an asset"):
        generate_promo(
            PromoOptions(source=None, output_dir=tmp_path / "out", plan_path=plan_path)
        )


def test_generate_promo_requires_a_plan_without_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs --plan"):
        generate_promo(PromoOptions(source=None, output_dir=tmp_path / "out"))


def test_clip_asset_renders_the_local_recording(monkeypatch, tmp_path: Path) -> None:
    recording = tmp_path / "dashboard.mp4"
    recording.write_bytes(b"")
    captured = {}

    def fake_render(clip, output, **kwargs):
        captured["clip"] = clip
        captured["kwargs"] = kwargs
        return output

    monkeypatch.setattr(ffmpeg, "render_video_segment", fake_render)
    scene = PromoScene.model_validate(
        {"asset": {"kind": "clip", "value": str(recording), "start": 2.0, "speed": 1.5}}
    )
    item = _TimedScene(scene=scene, start=0.0, duration=4.0)

    _render_scene_segment(item, 1, None, tmp_path, PromoOptions(source=None, output_dir=tmp_path))

    assert captured["clip"] == recording
    assert captured["kwargs"]["start"] == 2.0
    assert captured["kwargs"]["speed"] == 1.5
    assert captured["kwargs"]["duration"] == 4.0


def test_clip_asset_reports_a_missing_recording(tmp_path: Path) -> None:
    scene = PromoScene.model_validate({"asset": {"kind": "clip", "value": str(tmp_path / "gone.mp4")}})
    item = _TimedScene(scene=scene, start=0.0, duration=4.0)

    with pytest.raises(FileNotFoundError, match="Scene 1 clip not found"):
        _render_scene_segment(item, 1, None, tmp_path, PromoOptions(source=None, output_dir=tmp_path))


def test_render_video_segment_trims_and_retimes(monkeypatch, tmp_path: Path) -> None:
    captured = {}
    monkeypatch.setattr(ffmpeg, "run", lambda command, timeout=None: captured.update(command=command))

    ffmpeg.render_video_segment(
        Path("recording.mp4"), tmp_path / "seg.mp4", duration=4.0, start=1.5, speed=2.0
    )

    command = captured["command"]
    assert command[command.index("-ss") + 1] == "1.500"
    # -ss must precede -i so the seek applies to the input, not the output.
    assert command.index("-ss") < command.index("-i")
    assert "setpts=0.500000*PTS" in command[command.index("-vf") + 1]


def test_render_video_segment_omits_seek_when_untrimmed(monkeypatch, tmp_path: Path) -> None:
    captured = {}
    monkeypatch.setattr(ffmpeg, "run", lambda command, timeout=None: captured.update(command=command))

    ffmpeg.render_video_segment(Path("recording.mp4"), tmp_path / "seg.mp4", duration=4.0)

    assert "-ss" not in captured["command"]
    assert "setpts" not in captured["command"][captured["command"].index("-vf") + 1]


def test_overlays_render_footnotes_and_boxed_key_messages(tmp_path: Path) -> None:
    output = write_promo_overlays(
        [(0.0, 4.0, "One organized view")],
        tmp_path / "overlays.ass",
        width=1920,
        height=1080,
        footnotes=[(0.0, 4.0, "Reimbursement is not guaranteed.")],
        caption_style="box",
    )
    text = output.read_text()

    assert "Style: Note," in text
    # Footnotes keep their sentence case; key messages are set in caps.
    assert "Reimbursement is not guaranteed." in text
    assert "ONE ORGANIZED VIEW" in text
    # BorderStyle 3 draws the navy plate that keeps text legible on white UI.
    assert ",3,6,0," in text
    assert "&H2020130E" in text


def test_outline_captions_stay_the_default(tmp_path: Path) -> None:
    output = write_promo_overlays(
        [(0.0, 4.0, "One organized view")], tmp_path / "overlays.ass", width=1920, height=1080
    )
    text = output.read_text()

    assert ",1,4,2," in text
    assert "&H66000000" in text


def test_short_clip_warns_that_it_will_loop(monkeypatch, tmp_path, capsys) -> None:
    recording = tmp_path / "roster.mp4"
    recording.write_bytes(b"")
    monkeypatch.setattr(ffmpeg, "render_video_segment", lambda clip, output, **kwargs: output)
    monkeypatch.setattr(ffmpeg, "probe_duration", lambda path: 8.3)

    scene = PromoScene.model_validate(
        {"asset": {"kind": "clip", "value": str(recording), "start": 5.6}}
    )
    item = _TimedScene(scene=scene, start=0.0, duration=3.4)

    _render_scene_segment(item, 6, None, tmp_path, PromoOptions(source=None, output_dir=tmp_path))

    # 8.3 - 5.6 = 2.7s of footage for a 3.4s shot.
    warning = capsys.readouterr().err
    assert "will loop" in warning
    assert "Scene 6" in warning


def test_a_long_enough_clip_warns_about_nothing(monkeypatch, tmp_path, capsys) -> None:
    recording = tmp_path / "roster.mp4"
    recording.write_bytes(b"")
    monkeypatch.setattr(ffmpeg, "render_video_segment", lambda clip, output, **kwargs: output)
    monkeypatch.setattr(ffmpeg, "probe_duration", lambda path: 8.3)

    # Half speed turns 2.7s of footage into 5.4s, which covers the shot.
    scene = PromoScene.model_validate(
        {"asset": {"kind": "clip", "value": str(recording), "start": 5.6, "speed": 0.5}}
    )
    item = _TimedScene(scene=scene, start=0.0, duration=3.4)

    _render_scene_segment(item, 6, None, tmp_path, PromoOptions(source=None, output_dir=tmp_path))

    assert capsys.readouterr().err == ""
