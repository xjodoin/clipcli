"""Scripted screen capture: a real web app, driven and recorded as film footage.

A product film is most convincing when the product scenes are the product. This
drives a running app with Playwright — navigating real routes, moving a synthetic
cursor, typing into real inputs — and converts each take into the same 1080p MP4
shape as every other scene asset, so a storyboard can drop it in as a ``clip``.

The engine is generic; everything app-specific lives in a JSON shot list the film
owns::

    {
      "base_url": "http://localhost:9137",
      "viewport": {"width": 1600, "height": 900},
      "query": {"lng": "en"},
      "init_scripts": ["capture/session.js"],
      "fixtures": [
        {"match": "**/api/patients**", "file": "fixtures/patients.json", "paginate": true},
        {"match": "**/api/**", "json": []}
      ],
      "shots": [
        {"name": "roster", "url": "/dashboard", "wait_for": "text=Rosalind",
         "actions": [{"wait": 800}, {"move": "text=148/92"}, {"scan": true}]}
      ]
    }

Needs Playwright and its Chromium build::

    pip install 'clipcli[motion]'
    playwright install chromium
"""

from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlsplit, urlunsplit

from . import ffmpeg
from .motion import MotionUnavailable

_ASSETS = Path(__file__).parent / "assets" / "capture"

#: Chrome the recording should never show: cookie banners, dev overlays, the
#: scrollbar. A film adds its own with `hide_css` in the shot list.
DEFAULT_HIDE_CSS = """
::-webkit-scrollbar { width: 0 !important; height: 0 !important; }
[data-testid='dev-overlay'], #webpack-dev-server-client-overlay { display: none !important; }
"""


def cursor_js() -> str:
    return (_ASSETS / "cursor.js").read_text(encoding="utf-8")


@dataclass
class CaptureResult:
    name: str
    file: Path
    duration: float
    url: str
    note: str = ""


def _catch_all_rule(pattern: str) -> dict[str, Any]:
    return {"regex": pattern[3:]} if pattern.startswith("re:") else {"match": pattern}


@dataclass
class _Fixtures:
    """Route rules that answer the app's API calls from files on disk.

    First match wins, so a shot list reads top to bottom: specific paths first,
    then a catch-all. Anything that matches no rule is served an empty list and
    recorded as a miss, which makes adding a screen a loop of *record it, read
    the misses, write the fixture it asked for*.
    """

    rules: list[dict[str, Any]]
    root: Path
    catch_all: str | None = None
    """Glob (or `re:`-prefixed regex) for requests this mock owns. Anything that
    matches it but no rule is answered empty and recorded as a miss; anything
    else falls through to the real server."""
    misses: set[str] = field(default_factory=set)

    @staticmethod
    def _matches(rule: dict[str, Any], url: str, path: str) -> bool:
        """Match a rule against a request, by glob or by regex.

        API paths are full of ids and trailing slashes that globs express badly,
        so a rule can say `regex` instead of `match` and read like the router it
        is standing in for.
        """
        if "regex" in rule:
            return re.search(rule["regex"], path) is not None or re.search(rule["regex"], url) is not None
        pattern = rule.get("match", "")
        return fnmatch.fnmatch(url, pattern) or fnmatch.fnmatch(path, pattern)

    def answer(self, url: str) -> tuple[Any, int] | None:
        path = urlparse(url).path
        for rule in self.rules:
            if not self._matches(rule, url, path):
                continue
            status = int(rule.get("status", 200))
            if "json" in rule:
                payload = rule["json"]
            elif "file" in rule:
                payload = json.loads((self.root / rule["file"]).read_text(encoding="utf-8"))
            else:
                payload = []
            if rule.get("paginate") and isinstance(payload, list):
                payload = {"count": len(payload), "next": None, "previous": None, "results": payload}
            return payload, status
        if self.catch_all and self._matches(_catch_all_rule(self.catch_all), url, path):
            self.misses.add(path)
            return {"count": 0, "next": None, "previous": None, "results": []}, 200
        return None


def _shot_url(base_url: str, url: str, query: dict[str, str]) -> str:
    absolute = url if url.startswith("http") else base_url.rstrip("/") + url
    if not query:
        return absolute
    parts = urlsplit(absolute)
    existing = parts.query
    extra = "&".join(f"{key}={value}" for key, value in query.items())
    return urlunsplit(parts._replace(query=f"{existing}&{extra}" if existing else extra))


def _perform(page, action: dict[str, Any]) -> None:
    """Run one scripted beat.

    Every pointer move goes through the drawn cursor *and* the real mouse: the
    drawn one is what the camera sees, the real one is what makes hover states
    fire.
    """
    if "wait" in action:
        page.wait_for_timeout(int(action["wait"]))
        return
    if action.get("scan"):
        _scan(page, float(action.get("scan_px", 260)))
        return
    if "scroll" in action:
        page.evaluate("(y) => window.scrollBy({top: y, behavior: 'smooth'})", action["scroll"])
        page.wait_for_timeout(700)
        return
    if "move" in action or "hover" in action:
        _move(page, action.get("move") or action["hover"], action.get("ms"))
        return
    if "move_to" in action:
        x, y = action["move_to"]
        page.evaluate("([x, y, ms]) => window.__clipcliCursor.moveTo(x, y, ms)", [x, y, action.get("ms")])
        page.mouse.move(x, y)
        return
    if "click" in action:
        _move(page, action["click"], action.get("ms"))
        page.evaluate("window.__clipcliCursor.ripple()")
        page.wait_for_timeout(160)
        page.locator(action["click"]).first.click()
        return
    if "click_at" in action:
        # Some rows carry no stable text of their own. Driving the cursor to a
        # point is honest here: it is what a person does.
        x, y = action["click_at"]
        page.evaluate("([x, y]) => window.__clipcliCursor.moveTo(x, y, null)", [x, y])
        page.mouse.move(x, y)
        page.evaluate("window.__clipcliCursor.ripple()")
        page.wait_for_timeout(160)
        page.mouse.click(x, y)
        return
    if "type" in action:
        selector, text = action["type"][0], action["type"][1]
        delay = action["type"][2] if len(action["type"]) > 2 else 110
        _move(page, selector, action.get("ms"))
        page.evaluate("window.__clipcliCursor.ripple()")
        page.locator(selector).first.click()
        page.locator(selector).first.type(text, delay=delay)
        return
    if "eval" in action:
        page.evaluate(action["eval"])
        return
    raise ValueError(f"Unknown capture action: {action}")


def _move(page, selector: str, ms: float | None) -> None:
    box = page.locator(selector).first.bounding_box()
    if box is None:
        raise RuntimeError(f"No bounding box for {selector}")
    x = box["x"] + box["width"] / 2
    y = box["y"] + box["height"] / 2
    page.evaluate("([x, y, ms]) => window.__clipcliCursor.moveTo(x, y, ms)", [x, y, ms])
    page.mouse.move(x, y)


def _scan(page, distance: float) -> None:
    """A slow drift down and partway back.

    A static panel — a chart, a report list — reads as a freeze-frame otherwise,
    and a little parallax keeps the shot alive without asking the fixture data to
    do something it can't.
    """
    page.evaluate(
        """(target) => new Promise((resolve) => {
            const max = Math.max(0, document.body.scrollHeight - window.innerHeight);
            const to = Math.min(max, target);
            if (to < 24) return setTimeout(resolve, 600);
            const t0 = performance.now(), dur = 2600;
            const step = (now) => {
                const p = Math.min(1, (now - t0) / dur);
                window.scrollTo(0, to * Math.sin(p * Math.PI * 0.75));
                if (p < 1) requestAnimationFrame(step); else resolve();
            };
            requestAnimationFrame(step);
        })""",
        distance,
    )


def capture_shots(
    shot_list: Path,
    output_dir: Path,
    *,
    only: list[str] | None = None,
) -> list[CaptureResult]:
    """Record every shot in ``shot_list`` (or only the named ones)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise MotionUnavailable(
            "Screen capture needs Playwright: pip install 'clipcli[motion]' "
            "&& playwright install chromium"
        ) from exc

    shot_list = shot_list.expanduser().resolve()
    spec = json.loads(shot_list.read_text(encoding="utf-8"))
    root = shot_list.parent
    base_url = spec.get("base_url", "http://localhost:3000")
    viewport = spec.get("viewport", {"width": 1600, "height": 900})
    query = spec.get("query", {})
    settle = float(spec.get("settle", 1.0))
    hide_css = DEFAULT_HIDE_CSS + spec.get("hide_css", "")
    fixtures = _Fixtures(
        rules=spec.get("fixtures", []),
        root=root,
        catch_all=spec.get("fixture_catch_all"),
    )
    shots = spec.get("shots", [])
    if only:
        shots = [shot for shot in shots if shot["name"] in only]
    if not shots:
        raise ValueError(f"No shots to record in {shot_list}")

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / ".raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    init_scripts = [(root / path).read_text(encoding="utf-8") for path in spec.get("init_scripts", [])]
    results: list[CaptureResult] = []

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
        failures: list[str] = []
        try:
            for shot in shots:
                try:
                    raw = _record_shot(
                        browser,
                        shot,
                        base_url=base_url,
                        viewport=viewport,
                        query=query,
                        settle=settle,
                        hide_css=hide_css,
                        fixtures=fixtures,
                        init_scripts=init_scripts,
                        raw_dir=raw_dir,
                        context_options=spec.get("context", {}),
                    )
                except RuntimeError as exc:
                    # One shot whose selector moved shouldn't cost the whole
                    # session — the others are already recorded, and the misses
                    # collected so far are what say why this one broke.
                    print(f"  ! {exc}")
                    failures.append(shot["name"])
                    continue
                mp4 = _convert(raw, output_dir / f"{shot['name']}.mp4", shot, settle)
                raw.unlink(missing_ok=True)
                results.append(
                    CaptureResult(
                        name=shot["name"],
                        file=mp4,
                        duration=round(ffmpeg.probe_duration(mp4), 2),
                        url=shot.get("url", ""),
                        note=shot.get("note", ""),
                    )
                )
        finally:
            browser.close()

    for leftover in raw_dir.glob("*"):
        leftover.unlink(missing_ok=True)
    raw_dir.rmdir()
    _write_manifest(output_dir / "shots.json", results, fixtures)
    if fixtures.misses:
        print(f"{len(fixtures.misses)} API path(s) had no fixture (served empty):")
        for miss in sorted(fixtures.misses):
            print(f"  {miss}")
    if failures:
        print(f"{len(failures)} shot(s) failed: {', '.join(failures)}")
    return results


def _record_shot(
    browser,
    shot: dict[str, Any],
    *,
    base_url: str,
    viewport: dict[str, int],
    query: dict[str, str],
    settle: float,
    hide_css: str,
    fixtures: _Fixtures,
    init_scripts: list[str],
    raw_dir: Path,
    context_options: dict[str, Any],
) -> Path:
    # The viewport must match the recording size exactly — Playwright letterboxes
    # a smaller page onto grey rather than filling the frame. A shot that needs to
    # get closer sets `zoom`, which reflows the layout like real browser zoom and
    # still rasterises at full size.
    context = browser.new_context(
        viewport=viewport,
        device_scale_factor=1,
        record_video_dir=str(raw_dir),
        record_video_size=viewport,
        **context_options,
    )
    for script in init_scripts:
        context.add_init_script(script)

    def handle(route) -> None:
        answer = fixtures.answer(route.request.url)
        if answer is None:
            route.continue_()
            return
        payload, status = answer
        route.fulfill(status=status, content_type="application/json", body=json.dumps(payload))

    if fixtures.rules or fixtures.catch_all:
        context.route("**/*", handle)

    page = context.new_page()
    try:
        page.goto(_shot_url(base_url, shot["url"], query), wait_until="networkidle", timeout=45_000)
        if shot.get("wait_for"):
            try:
                page.wait_for_selector(shot["wait_for"], timeout=20_000)
            except Exception:
                print(f"  ! wait_for {shot['wait_for']!r} never matched; continuing")
        if shot.get("zoom", 1) != 1:
            page.evaluate("(z) => { document.documentElement.style.zoom = String(z); }", shot["zoom"])
            page.wait_for_timeout(500)  # let the reflow settle
        page.add_style_tag(content=hide_css + shot.get("css", ""))
        if shot.get("js"):
            page.evaluate(shot["js"])
        page.evaluate(cursor_js())
        page.evaluate("document.fonts && document.fonts.ready")
        # Chart animations and web fonts settle inside the head that gets trimmed.
        page.wait_for_timeout(int(settle * 1000))
        page.evaluate("window.__clipcliCursor.show()")
        for action in shot.get("actions", []):
            _perform(page, action)
        page.wait_for_timeout(400)
    except Exception as exc:
        # Close the context so the partial video is flushed rather than left
        # locking the browser, then say which shot broke: a silently truncated
        # clip is worse than a build that stops.
        context.close()
        raise RuntimeError(f"Shot {shot['name']!r} failed: {exc}") from exc

    video = page.video
    context.close()  # flushes the WebM
    if video is None:
        raise RuntimeError(f"No video recorded for {shot['name']}")
    return Path(video.path())


def _convert(raw: Path, output: Path, shot: dict[str, Any], settle: float) -> Path:
    """Capture-size WebM -> 1080p MP4, with the pre-settle head trimmed off.

    A shot's optional ``crop`` is [w, h, x, y] in capture-space pixels and must be
    16:9, since anything else would be stretched by the fixed 1920x1080 scale.
    """
    filters = []
    if shot.get("crop"):
        width, height, x, y = shot["crop"]
        if abs(width / height - 16 / 9) > 0.01:
            raise ValueError(f"{shot['name']}: crop {width}x{height} is not 16:9 and would be stretched.")
        filters.append(f"crop={width}:{height}:{x}:{y}")
    filters += ["scale=1920:1080:flags=lanczos", "fps=30", "format=yuv420p"]
    ffmpeg.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{settle:.2f}",
            "-i", str(raw),
            "-vf", ",".join(filters),
            "-an",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "17",
            str(output),
        ]
    )
    return output


def _write_manifest(path: Path, results: list[CaptureResult], fixtures: _Fixtures) -> None:
    """Record what was captured, merging with any earlier run.

    Re-recording one shot has to stay additive, or a `--only` pass would drop
    every other clip out of the manifest the storyboard reads.
    """
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    # A run with fixture misses writes {"shots": [...], "fixture_misses": [...]};
    # a clean one writes the bare list. Read both, or the next `--only` run dies
    # on the manifest its predecessor wrote.
    if isinstance(previous, dict):
        previous = previous.get("shots", [])
    fresh = [
        {
            "name": result.name,
            "url": result.url,
            "note": result.note,
            "file": str(result.file),
            "duration": result.duration,
        }
        for result in results
    ]
    names = {entry["name"] for entry in fresh}
    merged = [entry for entry in previous if entry["name"] not in names] + fresh
    payload = {"shots": merged, "fixture_misses": sorted(fixtures.misses)} if fixtures.misses else merged
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
