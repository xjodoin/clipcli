import json
from pathlib import Path

import pytest

from clipcli import capture


def _fixtures(tmp_path: Path, rules, catch_all=None) -> capture._Fixtures:
    return capture._Fixtures(rules=rules, root=tmp_path, catch_all=catch_all)


def test_shot_url_pins_query_parameters() -> None:
    assert capture._shot_url("http://localhost:9137/", "/dashboard", {"lng": "en"}) == (
        "http://localhost:9137/dashboard?lng=en"
    )
    # A route that already carries a query keeps it.
    assert capture._shot_url("http://x", "/a?tab=1", {"lng": "en"}) == "http://x/a?tab=1&lng=en"
    assert capture._shot_url("http://x", "http://other/z", {}) == "http://other/z"


def test_first_matching_fixture_wins(tmp_path: Path) -> None:
    (tmp_path / "roster.json").write_text(json.dumps([{"name": "Jamie"}]))
    fixtures = _fixtures(
        tmp_path,
        [
            {"match": "**/api/patients**", "file": "roster.json", "paginate": True},
            {"match": "**/api/**", "json": {"any": True}},
        ],
    )

    payload, status = fixtures.answer("http://app/api/patients?page=1")
    assert status == 200
    assert payload == {"count": 1, "next": None, "previous": None, "results": [{"name": "Jamie"}]}
    assert fixtures.answer("http://app/api/other")[0] == {"any": True}


def test_unmatched_api_calls_are_served_empty_and_recorded(tmp_path: Path) -> None:
    """Adding a screen is: record it, read the misses, write the fixture it asked
    for. That only works if a gap answers something harmless and says so."""
    fixtures = _fixtures(tmp_path, [{"match": "**/api/me", "json": {}}], catch_all="**/api/**")

    payload, status = fixtures.answer("http://app/api/questionnaires?limit=5")
    assert (status, payload["results"]) == (200, [])
    assert fixtures.misses == {"/api/questionnaires"}


def test_non_api_requests_fall_through_to_the_real_server(tmp_path: Path) -> None:
    fixtures = _fixtures(tmp_path, [{"match": "**/api/**", "json": []}], catch_all="**/api/**")
    assert fixtures.answer("http://app/static/main.js") is None


def test_a_crop_that_is_not_16_9_is_refused(tmp_path: Path) -> None:
    """A non-16:9 crop would be stretched by the fixed 1080p scale, which is
    invisible in the build log and obvious in the film."""
    with pytest.raises(ValueError, match="16:9"):
        capture._convert(tmp_path / "raw.webm", tmp_path / "out.mp4", {"name": "s", "crop": [800, 800, 0, 0]}, 1.0)


class _FakePage:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.mouse = self
        self.keyboard = self

    def wait_for_timeout(self, ms):
        self.calls.append(("wait", ms))

    def evaluate(self, script, arg=None):
        self.calls.append(("eval", script if arg is None else arg))

    def move(self, x, y):
        self.calls.append(("mouse", x, y))

    def locator(self, selector):
        page = self

        class _Loc:
            first = property(lambda self: self)

            def bounding_box(self):
                return {"x": 10, "y": 20, "width": 100, "height": 40}

            def click(self):
                page.calls.append(("click", selector))

            def type(self, text, delay=0):
                page.calls.append(("type", selector, text))

        return _Loc()


def test_actions_drive_the_drawn_cursor_and_the_real_mouse() -> None:
    """The drawn cursor is what the camera sees; the real pointer is what makes
    hover states fire. A move that only did one of them would look wrong."""
    page = _FakePage()
    capture._perform(page, {"move": "text=Total"})

    assert ("mouse", 60.0, 40.0) in page.calls
    assert any(call[0] == "eval" and call[1] == [60.0, 40.0, None] for call in page.calls)


def test_typing_clicks_the_field_first() -> None:
    page = _FakePage()
    capture._perform(page, {"type": ["input", "Jamie", 90]})
    assert ("click", "input") in page.calls
    assert ("type", "input", "Jamie") in page.calls


def test_an_unknown_action_is_an_error() -> None:
    with pytest.raises(ValueError, match="Unknown capture action"):
        capture._perform(_FakePage(), {"teleport": True})


def test_manifest_merges_with_an_earlier_run(tmp_path: Path) -> None:
    """`--only` re-records one shot; the storyboard still reads every other clip
    out of the same manifest."""
    path = tmp_path / "shots.json"
    path.write_text(json.dumps([{"name": "old", "file": "a.mp4", "duration": 3.0}]))
    results = [capture.CaptureResult(name="new", file=tmp_path / "b.mp4", duration=4.0, url="/x")]

    capture._write_manifest(path, results, _fixtures(tmp_path, []))

    names = [entry["name"] for entry in json.loads(path.read_text())]
    assert names == ["old", "new"]


def test_a_rule_can_match_by_regex(tmp_path: Path) -> None:
    """API paths carry ids and trailing slashes that globs express badly."""
    fixtures = _fixtures(
        tmp_path,
        [{"regex": r"/api/account/[^/]+/$", "json": {"first_name": "Jamie"}}],
        catch_all=r"re:/api/",
    )

    assert fixtures.answer("http://app/api/account/1004/")[0] == {"first_name": "Jamie"}
    assert fixtures.answer("http://app/api/account/")[0]["results"] == []
    assert fixtures.answer("http://app/assets/logo.svg") is None


def test_manifest_records_fixture_misses_alongside_the_shots(tmp_path: Path) -> None:
    """A miss is the whole debugging loop for a screen that renders empty, so it
    has to survive the run rather than scroll past in a log."""
    fixtures = _fixtures(tmp_path, [], catch_all="**/api/**")
    fixtures.answer("http://app/api/questionnaires")

    path = tmp_path / "shots.json"
    capture._write_manifest(path, [], fixtures)

    assert json.loads(path.read_text())["fixture_misses"] == ["/api/questionnaires"]


def test_the_manifest_can_be_read_back_in_either_shape(tmp_path: Path) -> None:
    """A run with fixture misses writes a dict; a clean one writes a list. The
    next `--only` run has to read whichever its predecessor left."""
    path = tmp_path / "shots.json"
    path.write_text(json.dumps({
        "shots": [{"name": "roster", "file": "roster.mp4", "duration": 8.0}],
        "fixture_misses": ["/api/thing"],
    }))
    results = [capture.CaptureResult(name="alerts", file=tmp_path / "a.mp4", duration=6.0, url="/x")]

    capture._write_manifest(path, results, _fixtures(tmp_path, []))

    names = [entry["name"] for entry in json.loads(path.read_text())]
    assert names == ["roster", "alerts"]
