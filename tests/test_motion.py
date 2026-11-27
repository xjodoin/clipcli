import json
from pathlib import Path

import pytest

from clipcli import motion, promo
from clipcli.models import PromoAsset, PromoScene


def test_wrap_fragment_inlines_the_kit_and_project_styles() -> None:
    document = motion.wrap_fragment(
        '<div class="stage">hi</div>',
        css=[":root { --teal: #ff0000; }"],
        size=(1280, 720),
    )

    assert document.startswith("<!doctype html>")
    assert '<div class="stage">hi</div>' in document
    assert "--teal" in document
    # The project sheet has to come after the kit, or its overrides lose.
    assert document.index("#ff0000") > document.index("data-anim")
    assert "width:1280px;height:720px" in document
    assert "window.startScene" in document


def test_render_scene_rejects_a_missing_fragment(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        motion.render_scene(tmp_path / "nope.html", tmp_path / "out.mp4", seconds=2)


def test_render_scene_cached_reuses_a_current_render(tmp_path: Path, monkeypatch) -> None:
    fragment = tmp_path / "scene.html"
    fragment.write_text("<div class='stage'></div>")
    rendered = tmp_path / "scene.mp4"
    rendered.write_bytes(b"x")

    calls: list[float] = []
    monkeypatch.setattr(motion.ffmpeg, "probe_duration", lambda path: 12.0)
    monkeypatch.setattr(
        motion, "render_scene", lambda *a, **k: calls.append(k["seconds"]) or rendered
    )

    assert motion.render_scene_cached(fragment, rendered, seconds=8.0) == rendered
    assert calls == []


def test_render_scene_cached_rebuilds_for_a_longer_shot(tmp_path: Path, monkeypatch) -> None:
    """A scene re-times when narration does; a clip that no longer fills its shot
    would otherwise be silently looped by the montage."""
    fragment = tmp_path / "scene.html"
    fragment.write_text("<div class='stage'></div>")
    rendered = tmp_path / "scene.mp4"
    rendered.write_bytes(b"x")

    calls: list[float] = []
    monkeypatch.setattr(motion.ffmpeg, "probe_duration", lambda path: 6.0)
    monkeypatch.setattr(
        motion, "render_scene", lambda *a, **k: (calls.append(k["seconds"]), rendered)[1]
    )

    motion.render_scene_cached(fragment, rendered, seconds=9.0)
    assert calls == [9.0]


def test_render_scene_cached_rebuilds_when_the_fragment_changed(tmp_path: Path, monkeypatch) -> None:
    fragment = tmp_path / "scene.html"
    fragment.write_text("<div class='stage'></div>")
    rendered = tmp_path / "scene.mp4"
    rendered.write_bytes(b"x")
    import os

    old = rendered.stat().st_mtime - 60
    os.utime(rendered, (old, old))

    calls: list[float] = []
    monkeypatch.setattr(motion.ffmpeg, "probe_duration", lambda path: 30.0)
    monkeypatch.setattr(
        motion, "render_scene", lambda *a, **k: (calls.append(k["seconds"]), rendered)[1]
    )

    motion.render_scene_cached(fragment, rendered, seconds=4.0)
    assert calls == [4.0]


def test_motion_scene_renders_a_beat_longer_than_its_shot(tmp_path: Path, monkeypatch) -> None:
    """The montage trims the tail; running out of picture would freeze the frame."""
    fragment = tmp_path / "loop.html"
    fragment.write_text("<div class='stage'></div>")
    asked: dict = {}

    def fake_render(frag, out, *, seconds, css=(), size=motion.STAGE):
        asked.update(fragment=frag, seconds=seconds, css=list(css))
        return out

    monkeypatch.setattr(promo.motion, "render_scene_cached", fake_render)
    asset = PromoAsset(kind="motion", value=str(fragment))
    promo._resolve_motion_asset(asset, 3, tmp_path, 7.5, str(tmp_path / "brand.css"))

    assert asked["seconds"] == pytest.approx(7.9)
    assert asked["fragment"] == fragment
    assert asked["css"] == [tmp_path / "brand.css"]


def test_a_built_scene_caches_by_name_not_position(tmp_path: Path, monkeypatch) -> None:
    """Inserting a shot early in a film must not re-render everything after it."""
    fragment = tmp_path / "loop.html"
    fragment.write_text("<div class='stage'></div>")
    seen: list = []

    def fake_render(frag, out, *, seconds, css=(), size=motion.STAGE):
        seen.append(out)
        return out

    monkeypatch.setattr(promo.motion, "render_scene_cached", fake_render)
    asset = PromoAsset(kind="motion", value=str(fragment))
    promo._resolve_motion_asset(asset, 4, tmp_path, 5.0, "")
    promo._resolve_motion_asset(asset, 9, tmp_path, 5.0, "")

    assert seen[0] == seen[1] == tmp_path / "motion" / "loop.mp4"


def test_a_kit_change_invalidates_every_built_scene(tmp_path: Path, monkeypatch) -> None:
    """The kit is shared, so a fix to it has to reach scenes whose own markup
    hasn't changed — otherwise the film keeps rendering the old bug."""
    import os

    fragment = tmp_path / "scene.html"
    fragment.write_text("<div class='stage'></div>")
    rendered = tmp_path / "scene.mp4"
    rendered.write_bytes(b"x")
    stale = rendered.stat().st_mtime - 3600
    os.utime(fragment, (stale, stale))

    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "kit.css").write_text(":root {}")
    (kit / "kit.js").write_text("//")
    monkeypatch.setattr(motion, "_ASSETS", kit)

    calls: list = []
    monkeypatch.setattr(motion.ffmpeg, "probe_duration", lambda path: 60.0)
    monkeypatch.setattr(motion, "render_scene", lambda *a, **k: (calls.append(k), rendered)[1])

    # Kit newer than the render: rebuild.
    motion.render_scene_cached(fragment, rendered, seconds=4.0)
    assert calls == [{"seconds": 4.0, "css": (), "size": motion.STAGE}]

    # Kit older than the render: the cached clip stands.
    calls.clear()
    older = rendered.stat().st_mtime - 60
    os.utime(kit / "kit.css", (older, older))
    os.utime(kit / "kit.js", (older, older))
    motion.render_scene_cached(fragment, rendered, seconds=4.0)
    assert calls == []


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            playwright.chromium.launch(channel="chromium").close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _chromium_available(), reason="Playwright Chromium not installed")
def test_check_scenes_flags_layout_faults(tmp_path: Path) -> None:
    from clipcli.motion import check_scenes

    good = tmp_path / "good.html"
    good.write_text('<div class="stage center"><h1 data-anim="up" data-at="3">Fine</h1></div>')
    bad = tmp_path / "bad.html"
    bad.write_text(
        '<div class="stage"><div style="display:flex">'
        '<div class="card" style="width:1200px">A</div><div class="card" style="width:1200px">B</div>'
        '</div><div class="card" style="position:absolute;left:1800px;top:100px;width:400px">off</div></div>'
    )

    results = check_scenes([good, bad], tmp_path / "out", sheet=tmp_path / "sheet.png")

    assert results[0]["faults"] == []
    kinds = {fault["kind"] for fault in results[1]["faults"]}
    assert {"squeezed", "off-frame"} <= kinds
    assert (tmp_path / "out" / "good.png").exists()
    assert (tmp_path / "sheet.png").exists()
    # The temporary document beside the fragment is cleaned up.
    assert not list(tmp_path.glob(".clipcli-check-*"))


@pytest.mark.skipif(not _chromium_available(), reason="Playwright Chromium not installed")
def test_check_scenes_ignores_footage_cropped_by_its_frame(tmp_path: Path) -> None:
    from clipcli.motion import check_scenes

    shot = tmp_path / "shot.png"
    import subprocess
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=white:s=400x900",
                    "-frames:v", "1", str(shot)], check=True)
    framed = tmp_path / "framed.html"
    framed.write_text(
        '<div class="stage center"><div style="position:absolute;right:40px;top:60px;width:400px;'
        'height:900px;overflow:hidden"><img src="shot.png" style="width:100%;transform:scale(1.4)"></div></div>'
    )

    results = check_scenes([framed], tmp_path / "out")

    assert results[0]["faults"] == []
