"""Built scenes: HTML fragments rendered to video by a headless browser.

Some beats of a product film can't be filmed and can't be screen-recorded — the
system-layer diagram, the data flow, the loop that ties the story together, the
phone whose app is native. Those are *motion scenes*: a fragment of HTML written
against the kit in ``assets/motion``, which clipcli wraps into a document, plays
once, and records at full frame size.

They behave like any other scene asset. ``{"kind": "motion", "value": "..."}`` in
a storyboard renders through here and lands in the montage as a clip, so a film
can mix built diagrams, real screen captures and generated footage without the
plan knowing the difference.

Needs Playwright and its Chromium build::

    pip install 'clipcli[motion]'
    playwright install chromium

The bundled headless shell cannot record video, so the full Chromium build is
required rather than optional.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from . import ffmpeg

#: Render canvas. Scenes are laid out in CSS pixels at exactly this size, so the
#: kit's type sizes mean the same thing in the markup and in the frame.
STAGE = (1920, 1080)

#: Seconds of settled page kept in front of the first move. Recording starts when
#: the browser context opens, before the page has painted, so the trim point is
#: measured in wall-clock: a small error then shows a little more of the empty
#: background instead of clipping the opening beat.
HEAD_HOLD = 0.2

_ASSETS = Path(__file__).parent / "assets" / "motion"


class MotionUnavailable(RuntimeError):
    """Playwright, or its Chromium build, isn't installed."""


def kit_css() -> str:
    return (_ASSETS / "kit.css").read_text(encoding="utf-8")


def kit_js() -> str:
    return (_ASSETS / "kit.js").read_text(encoding="utf-8")


def kit_icons() -> str:
    """The bundled icon sprite, injected into every scene.

    A diagram of labelled rectangles reads as a slide; one line-drawn mark per
    item is what makes it read as a designed frame. Cheap enough to be a default.
    """
    return (_ASSETS / "icons.svg").read_text(encoding="utf-8")


def wrap_fragment(fragment: str, *, css: Sequence[str] = (), size: tuple[int, int] = STAGE) -> str:
    """Build the full document clipcli renders for a scene fragment.

    A fragment is markup only — usually one ``<div class="stage">``. The kit
    stylesheet, any project stylesheets, and the kit runtime are inlined here so
    a scene file carries no boilerplate and no paths that could break when the
    film moves.
    """
    width, height = size
    sheets = "\n".join(f"<style>\n{sheet}\n</style>" for sheet in [kit_css(), *css])
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<style>html,body{{width:{width}px;height:{height}px;}}</style>\n"
        f"{sheets}\n"
        "</head>\n<body>\n"
        f"{kit_icons()}\n"
        f"{fragment}\n"
        f"<script>\n{kit_js()}\n</script>\n"
        "</body>\n</html>\n"
    )


def render_scene(
    fragment_path: Path,
    output: Path,
    *,
    seconds: float,
    size: tuple[int, int] = STAGE,
    css: Sequence[Path] = (),
    keep_document: bool = False,
) -> Path:
    """Render one scene fragment to an MP4 of ``seconds`` playing time.

    The wrapped document is written beside the fragment so relative references in
    the markup — a logo, a screenshot, a font — resolve exactly as they do when
    the fragment is opened by hand during authoring.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise MotionUnavailable(
            "Motion scenes need Playwright: pip install 'clipcli[motion]' "
            "&& playwright install chromium"
        ) from exc

    fragment_path = fragment_path.expanduser().resolve()
    if not fragment_path.exists():
        raise FileNotFoundError(f"Motion scene not found: {fragment_path}")

    document = wrap_fragment(
        fragment_path.read_text(encoding="utf-8"),
        css=[Path(sheet).expanduser().resolve().read_text(encoding="utf-8") for sheet in css],
        size=size,
    )
    page_path = fragment_path.parent / f".clipcli-motion-{fragment_path.stem}.html"
    page_path.write_text(document, encoding="utf-8")

    output.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = output.parent / f".raw-{fragment_path.stem}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    width, height = size

    try:
        with sync_playwright() as playwright:
            try:
                # The bundled headless shell can't record video; this is the full build.
                browser = playwright.chromium.launch(
                    channel="chromium",
                    args=["--force-color-profile=srgb", "--hide-scrollbars"],
                )
            except Exception as exc:
                raise MotionUnavailable(
                    "Chromium isn't installed for Playwright: playwright install chromium"
                ) from exc
            context = browser.new_context(
                viewport={"width": width, "height": height},
                # Anything but 1:1 would rasterise the layout at a different size
                # than the frame it is being recorded into.
                device_scale_factor=1,
                record_video_dir=str(raw_dir),
                record_video_size={"width": width, "height": height},
            )
            started = time.monotonic()
            page = context.new_page()
            try:
                page.goto(page_path.as_uri(), wait_until="load", timeout=20_000)
                page.wait_for_function("window.__motionReady === true", timeout=10_000)
                page.evaluate("document.fonts && document.fonts.ready")
                page.wait_for_timeout(400)  # layout and web fonts settle
                released = time.monotonic() - started
                page.evaluate("window.startScene()")
                page.wait_for_timeout(int(seconds * 1000) + 300)
            finally:
                video = page.video
                context.close()  # flushes the WebM
                browser.close()
            if video is None:
                raise RuntimeError(f"No video recorded for {fragment_path.name}")
            raw = Path(video.path())

        trim = max(0.0, released - HEAD_HOLD)
        _convert(raw, output, trim=trim, length=seconds + HEAD_HOLD, size=size)
    finally:
        if not keep_document:
            page_path.unlink(missing_ok=True)
        for leftover in raw_dir.glob("*"):
            leftover.unlink(missing_ok=True)
        raw_dir.rmdir()
    return output


#: Finds the layout faults that are easy to miss in a moving render and obvious
#: on a big screen. Runs against a scene's final frame.
_LAYOUT_PROBE = r"""
(() => {
  const W = innerWidth, H = innerHeight, faults = [];
  const label = (el) => {
    let s = el.tagName.toLowerCase();
    if (el.id) s += '#' + el.id;
    if (el.classList.length) s += '.' + [...el.classList].join('.');
    const text = (el.innerText || '').trim().replace(/\s+/g, ' ').slice(0, 48);
    return text ? `${s} "${text}"` : s;
  };
  const visible = (el) => {
    const cs = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    return cs.display !== 'none' && cs.visibility !== 'hidden' && r.width > 0 && r.height > 0;
  };
  const flagged = new Set();
  const report = (kind, el, detail) => {
    for (let a = el.parentElement; a; a = a.parentElement) if (flagged.has(a)) return;
    flagged.add(el);
    faults.push({ kind, element: label(el), detail });
  };
  const all = [...document.querySelectorAll('.stage *')].filter(
    (el) => !(el.closest('svg') && el.tagName.toLowerCase() !== 'svg') && visible(el));
  // What actually shows: the box cut down by every clipping ancestor, so a
  // zoomed screenshot inside a phone's glass is judged by the glass, not the zoom.
  const shown = (el) => {
    const r = el.getBoundingClientRect();
    let { left, top, right, bottom } = r;
    // Containers inside the scene only: the stage clips to the frame, which is the fault itself.
    for (let a = el.parentElement; a && !a.classList.contains('stage'); a = a.parentElement) {
      const cs = getComputedStyle(a);
      if (!['hidden', 'clip'].includes(cs.overflowX) && !['hidden', 'clip'].includes(cs.overflowY)) continue;
      const b = a.getBoundingClientRect();
      left = Math.max(left, b.left); top = Math.max(top, b.top);
      right = Math.min(right, b.right); bottom = Math.min(bottom, b.bottom);
    }
    return { left, top, right, bottom };
  };
  // Footage is cropped on purpose (object-fit, a push-in): never a layout fault.
  const media = (el) => ['img', 'video', 'canvas', 'picture'].includes(el.tagName.toLowerCase());
  // A push-in: something scaled up on purpose, whose own layout box still fits.
  const zoomed = (el, box) => {
    const b = box.getBoundingClientRect();
    for (let a = el; a && a !== box; a = a.parentElement)
      if (getComputedStyle(a).transform !== 'none' && a.offsetWidth <= b.width + 2 && a.offsetHeight <= b.height + 2)
        return true;
    return false;
  };
  for (const el of all) {
    const r = shown(el);
    if (r.right <= r.left || r.bottom <= r.top) continue;
    if (r.right > W + 1 || r.bottom > H + 1 || r.left < -1 || r.top < -1)
      report('off-frame', el, `spans ${Math.round(r.left)},${Math.round(r.top)} to ${Math.round(r.right)},${Math.round(r.bottom)} in a ${W}x${H} frame`);
  }
  for (const el of all) {
    const declared = parseFloat(el.style.width);
    const r = el.getBoundingClientRect();
    const zoom = parseFloat(getComputedStyle(el).zoom) || 1;
    if (declared && r.width < declared * zoom - 4)
      report('squeezed', el, `declared ${declared}px wide, laid out at ${Math.round(r.width)}px: its row is too full`);
  }
  for (const box of all) {
    const cs = getComputedStyle(box);
    if (!['hidden', 'clip'].includes(cs.overflowX) && !['hidden', 'clip'].includes(cs.overflowY)) continue;
    const b = box.getBoundingClientRect();
    for (const el of box.querySelectorAll('*')) {
      if (el.closest('svg') && el.tagName.toLowerCase() !== 'svg') continue;
      if (!visible(el) || flagged.has(el) || media(el) || zoomed(el, box)) continue;
      const r = el.getBoundingClientRect();
      if (r.bottom > b.bottom + 2 || r.right > b.right + 2)
        report('clipped', el, `cut off by ${label(box)}`);
    }
  }
  for (const stage of document.querySelectorAll('.stage.captioned')) {
    for (const el of stage.querySelectorAll('*')) {
      if (!visible(el) || el.classList.contains('foot') || el.closest('.foot')) continue;
      if (el.getBoundingClientRect().bottom > H - 200 + 1 && !flagged.has(el)) {
        report('under-captions', el, 'reaches into the lower band burned-in key messages use');
      }
    }
  }
  return faults;
})()
"""

#: Plays every animation to its end at once, so a screenshot shows the final frame.
_FINISH_NOW = (
    "<style>body.play *, body.play *::before, body.play *::after {"
    "animation-delay: 0s !important; animation-duration: 0.001s !important;"
    "animation-iteration-count: 1 !important; }</style>"
)


def check_scenes(
    fragments: Sequence[Path],
    output_dir: Path,
    *,
    css: Sequence[Path] = (),
    size: tuple[int, int] = STAGE,
    sheet: Path | None = None,
) -> list[dict]:
    """Final frame of each scene as a PNG, its layout faults, and a contact sheet.

    Authoring a built film means many scenes whose layout only shows once every
    element has animated in. Recording each to video to look at it costs a render
    per scene; this lays them all out in seconds, and catches the faults a moving
    render hides: content off the frame, a flex row squeezing a block below the
    width it asked for, text cut off by its container, content under the captions.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise MotionUnavailable(
            "Motion scenes need Playwright: pip install 'clipcli[motion]' "
            "&& playwright install chromium"
        ) from exc

    sheets = [Path(sheet_path).expanduser().resolve().read_text(encoding="utf-8") for sheet_path in css]
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    width, height = size
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="chromium", args=["--hide-scrollbars"])
        except Exception as exc:
            raise MotionUnavailable(
                "Chromium isn't installed for Playwright: playwright install chromium"
            ) from exc
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
        try:
            for fragment in fragments:
                fragment = Path(fragment).expanduser().resolve()
                document = wrap_fragment(fragment.read_text(encoding="utf-8"), css=sheets, size=size)
                document = document.replace("</head>", _FINISH_NOW + "\n</head>", 1)
                # Beside the fragment, so its relative images resolve as in a render.
                page_path = fragment.parent / f".clipcli-check-{fragment.stem}.html"
                page_path.write_text(document, encoding="utf-8")
                try:
                    page.goto(page_path.as_uri(), wait_until="load", timeout=20_000)
                    page.wait_for_function("window.__motionReady === true", timeout=10_000)
                    page.evaluate("window.startScene()")
                    page.wait_for_timeout(250)
                    poster = output_dir / f"{fragment.stem}.png"
                    page.screenshot(path=str(poster))
                    faults = page.evaluate(_LAYOUT_PROBE)
                finally:
                    page_path.unlink(missing_ok=True)
                results.append({"scene": str(fragment), "poster": str(poster), "faults": faults})
        finally:
            browser.close()
    if sheet is not None and results:
        _contact_sheet([Path(result["poster"]) for result in results], sheet)
    return results


def _contact_sheet(posters: list[Path], output: Path, *, columns: int = 4) -> Path:
    """Tile posters with their file names, in order, so a sheet can be read back."""
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs: list[str] = []
    labelled: list[str] = []
    for index, poster in enumerate(posters):
        inputs += ["-i", str(poster)]
        name = poster.stem.replace("'", "").replace(":", " ")
        labelled.append(
            f"[{index}:v]scale=640:360,drawbox=y=0:w=iw:h=34:color=black@0.7:t=fill,"
            f"drawtext=text='{index + 1:02d} {name}':x=10:y=8:fontsize=20:fontcolor=white[t{index}]"
        )
    blank = len(posters) % columns
    if blank:
        for extra in range(columns - blank):
            labelled.append(f"color=c=white:s=640x360:d=1[t{len(posters) + extra}]")
    count = len(posters) + ((columns - blank) % columns)
    rows = count // columns
    graph = ";".join(labelled) + ";" + "".join(f"[t{i}]" for i in range(count)) + (
        f"xstack=inputs={count}:layout="
        + "|".join(f"{(i % columns) * 640}_{(i // columns) * 360}" for i in range(count))
        + "[out]"
    ) if count > 1 else ";".join(labelled).replace("[t0]", "[out]")
    ffmpeg.run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "[out]", "-frames:v", "1", str(output)])
    del rows
    return output


def _convert(raw: Path, output: Path, *, trim: float, length: float, size: tuple[int, int]) -> Path:
    width, height = size
    ffmpeg.run(
        [
            "ffmpeg",
            "-y",
            "-ss", f"{trim:.2f}",
            "-t", f"{length:.2f}",
            "-i", str(raw),
            "-vf", f"scale={width}:{height}:flags=lanczos,fps=30,format=yuv420p",
            "-an",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "17",
            str(output),
        ]
    )
    return output


def render_scene_cached(
    fragment_path: Path,
    output: Path,
    *,
    seconds: float,
    css: Sequence[Path] = (),
    size: tuple[int, int] = STAGE,
) -> Path:
    """``render_scene``, skipped when the existing render is still current.

    Authoring a film means re-rendering the montage many times over scenes that
    haven't changed, so a scene is re-recorded only when its fragment (or a
    stylesheet it depends on) is newer than the clip, or when the shot it has to
    fill got longer.
    """
    if output.exists():
        # The kit is a source too: a fix to the shared stylesheet has to reach
        # every scene, not just the ones whose own markup happened to change.
        sources = [fragment_path, *[Path(sheet) for sheet in css], _ASSETS / "kit.css", _ASSETS / "kit.js"]
        newest = max((path.stat().st_mtime for path in sources if path.exists()), default=0.0)
        if output.stat().st_mtime >= newest:
            try:
                if ffmpeg.probe_duration(output) + 0.05 >= seconds:
                    return output
            except Exception:
                pass  # unreadable render; fall through and rebuild it
    return render_scene(fragment_path, output, seconds=seconds, css=css, size=size)
