import json
from pathlib import Path

import pytest

from clipcli import review


TIMING = {
    "title": "Pain Program",
    "duration": 385.0,
    "scenes": [
        {"index": 1, "start": 0.0, "end": 10.0, "asset_kind": "video", "asset": "out/stills/01.png", "vo": "Meet Jamie."},
        {"index": 2, "start": 10.0, "end": 26.0, "asset_kind": "motion", "asset": "motion/scenes/ecosystem-layers.html", "vo": "Her health system..."},
    ],
}


def _session(tmp_path: Path, timing=TIMING) -> review.ReviewSession:
    video = tmp_path / "promo.mp4"
    video.write_bytes(b"\x00" * 64)
    if timing is not None:
        (tmp_path / "promo-timing.json").write_text(json.dumps(timing))
    return review.ReviewSession(video, tmp_path / "feedback")


def test_a_note_resolves_to_the_scene_that_made_that_second() -> None:
    """The whole point: a timestamp is a comment, a scene is a work order."""
    assert review.scene_at(TIMING, 0.0)["index"] == 1
    assert review.scene_at(TIMING, 12.5)["asset"] == "motion/scenes/ecosystem-layers.html"
    # Boundaries belong to the scene that starts there, not the one that ended.
    assert review.scene_at(TIMING, 10.0)["index"] == 2
    assert review.scene_at(TIMING, 999.0) is None


def test_review_works_without_a_timing_manifest(tmp_path: Path, monkeypatch) -> None:
    """A cut from anywhere is still reviewable; it just can't name scenes."""
    session = _session(tmp_path, timing=None)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "looks good")

    note = session.add_note(at=4.0, audio=b"RIFF", frame_data_uri=_tiny_jpeg())

    assert note["scene"] is None
    assert "Unmatched" in session.as_markdown()


def test_a_note_keeps_its_audio_when_transcription_fails(tmp_path: Path, monkeypatch) -> None:
    """A failed transcription must degrade to 'go listen to it', never to a lost
    note — the reviewer has already spent the take."""
    session = _session(tmp_path)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "")

    note = session.add_note(at=12.0, audio=b"RIFF-audio", frame_data_uri=_tiny_jpeg())

    assert (session.out_dir / note["audio"]).read_bytes() == b"RIFF-audio"
    assert "see the audio file" in session.as_markdown()


def test_the_frame_the_reviewer_saw_is_saved_beside_the_note(tmp_path: Path, monkeypatch) -> None:
    session = _session(tmp_path)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "too big")

    note = session.add_note(at=12.0, audio=b"x", frame_data_uri=_tiny_jpeg())
    frame = session.out_dir / note["frame"]

    assert frame.exists() and frame.stat().st_size > 0
    assert note["timecode"] == "0:12"


def test_notes_are_grouped_by_scene_not_by_time(tmp_path: Path, monkeypatch) -> None:
    """Five notes about one diagram are one piece of work; reading them together
    is what makes that visible."""
    session = _session(tmp_path)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "note")

    session.add_note(at=12.0, audio=b"a", frame_data_uri=_tiny_jpeg())
    session.add_note(at=4.0, audio=b"b", frame_data_uri=_tiny_jpeg())
    session.add_note(at=20.0, audio=b"c", frame_data_uri=_tiny_jpeg())

    markdown = session.as_markdown()
    assert markdown.index("## Scene 1") < markdown.index("## Scene 2")
    # Scene 2 owns two of the three notes and is named once, with its source file.
    assert markdown.count("## Scene 2") == 1
    assert "motion/scenes/ecosystem-layers.html" in markdown
    assert markdown.count("- **") == 3


def test_every_note_rewrites_the_files_so_a_crash_costs_nothing(tmp_path: Path, monkeypatch) -> None:
    session = _session(tmp_path)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "keep me")
    session.add_note(at=1.0, audio=b"a", frame_data_uri=_tiny_jpeg())

    saved = json.loads((session.out_dir / "feedback.json").read_text())
    assert saved["notes"][0]["text"] == "keep me"
    assert (session.out_dir / "feedback.md").exists()


def test_a_missing_video_is_refused_before_a_server_starts(tmp_path: Path) -> None:
    with pytest.raises(review.ReviewError, match="No video"):
        review.ReviewSession(tmp_path / "nope.mp4")


def test_multipart_parsing_pulls_out_the_named_parts() -> None:
    boundary = "X"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"at\"\r\n\r\n12.5\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"n.webm\"\r\n"
        f"Content-Type: audio/webm\r\n\r\nBINARY\r\n"
        f"--{boundary}--\r\n"
    ).encode()

    fields = review._parse_multipart(body, f"multipart/form-data; boundary={boundary}")

    assert fields["at"] == b"12.5"
    assert fields["audio"] == b"BINARY"


def _tiny_jpeg() -> str:
    # A 1x1 JPEG, base64'd the way the browser hands one over.
    return (
        "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsL"
        "DBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAAB"
        "AAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AKp//2Q=="
    )


def test_a_typed_note_needs_no_microphone(tmp_path: Path, monkeypatch) -> None:
    """Voice is the fast path, not the only one — a reviewer on a bad mic (or in
    an open office) still has to be able to file the note."""
    session = _session(tmp_path)
    called = []
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: called.append(1) or "should not run")

    note = session.add_note(at=12.0, text="the diagram holds too long", frame_data_uri=_tiny_jpeg())

    assert note["text"] == "the diagram holds too long"
    assert note["audio"] is None
    assert called == []


def test_deleting_a_note_takes_its_frame_and_audio_with_it(tmp_path: Path, monkeypatch) -> None:
    """A misfired take left in the file is worse than a missing one: someone
    downstream has to decide what it meant."""
    session = _session(tmp_path)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "oops")
    note = session.add_note(at=12.0, audio=b"take", frame_data_uri=_tiny_jpeg())
    frame, audio = session.out_dir / note["frame"], session.out_dir / note["audio"]
    assert frame.exists() and audio.exists()

    assert session.remove_note(note["id"]) is True

    assert not frame.exists() and not audio.exists()
    assert json.loads((session.out_dir / "feedback.json").read_text())["notes"] == []
    assert session.remove_note("no-such-note") is False


def test_a_note_carries_a_url_so_its_frame_survives_a_reload(tmp_path: Path, monkeypatch) -> None:
    session = _session(tmp_path)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "text")
    note = session.add_note(at=1.0, audio=b"a", frame_data_uri=_tiny_jpeg())
    assert note["frame_url"] == f"/frames/{Path(note['frame']).name}"


def test_a_note_without_a_frame_still_files(tmp_path: Path, monkeypatch) -> None:
    """The markdown must not carry a broken image link for a note taken before
    the video had painted a frame."""
    session = _session(tmp_path)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "no picture")
    session.add_note(at=1.0, audio=b"a")
    assert "![frame]" not in session.as_markdown()


class _FakeHandler:
    """Just enough of BaseHTTPRequestHandler to exercise the range logic."""

    def __init__(self, session, range_header=None):
        self.headers = {"Range": range_header} if range_header else {}
        self.status = None
        self.sent = {}
        self.body = b""
        self.close_connection = False
        self._session = session

    def send_response(self, status):
        self.status = status

    def send_header(self, key, value):
        self.sent[key] = value

    def end_headers(self):
        pass

    @property
    def wfile(self):
        handler = self

        class _W:
            def write(self, chunk):
                handler.body += chunk

        return _W()


def _serve(session, range_header=None):
    """Run the real _serve_video against a stand-in handler."""
    handler_cls = review._handler(session)
    fake = _FakeHandler(session, range_header)
    # Bind the unbound method so the fake plays the part of `self`.
    handler_cls._serve_video(fake)
    return fake


def test_an_open_ended_range_is_capped_rather_than_streaming_the_whole_film(tmp_path: Path) -> None:
    """A browser buffering `bytes=0-` against a 100 MB answer aborts a huge
    transfer on every seek; the aborts are what corrupt playback."""
    session = _session(tmp_path)
    session.video.write_bytes(b"\xab" * (review.VIDEO_CHUNK * 2))

    fake = _serve(session, "bytes=0-")

    assert fake.status == 206
    assert len(fake.body) == review.VIDEO_CHUNK
    assert fake.sent["Content-Range"] == f"bytes 0-{review.VIDEO_CHUNK - 1}/{review.VIDEO_CHUNK * 2}"
    assert fake.sent["Accept-Ranges"] == "bytes"


def test_an_explicit_range_is_honoured_exactly(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.video.write_bytes(bytes(range(256)) * 8)

    fake = _serve(session, "bytes=100-199")

    assert fake.status == 206
    assert fake.body == (bytes(range(256)) * 8)[100:200]
    assert fake.sent["Content-Length"] == "100"


def test_a_range_past_the_end_is_refused_not_answered_empty(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.video.write_bytes(b"x" * 100)

    fake = _serve(session, "bytes=500-")

    assert fake.status == 416
    assert fake.sent["Content-Range"] == "bytes */100"


def test_transcription_is_serialised_across_threads(tmp_path: Path, monkeypatch) -> None:
    """The server is threaded and the model is not re-entrant: two notes recorded
    back to back must queue, not collide — a collision shows up as one note
    failing for no reason the reviewer can see."""
    import threading

    overlaps = []
    live = 0
    guard = threading.Lock()

    class _Model:
        def transcribe(self, audio, batch_size=8):
            nonlocal live
            with guard:
                live += 1
                overlaps.append(live)
            threading.Event().wait(0.05)
            with guard:
                live -= 1
            return {"segments": [{"text": "note"}]}

    monkeypatch.setattr(review, "load_model", lambda *a, **k: _Model())
    monkeypatch.setitem(__import__("sys").modules, "whisperx", type("W", (), {"load_audio": staticmethod(lambda p: p)}))

    audio = tmp_path / "a.webm"
    audio.write_bytes(b"x")
    threads = [threading.Thread(target=lambda: review.transcribe_note(audio)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert max(overlaps) == 1


def test_finishing_writes_the_files_and_signals_the_server_to_stop(tmp_path: Path, monkeypatch) -> None:
    """A review has to be endable from the page: whoever is watching may not have
    the terminal it was launched from, and 'go kill a process' is not an ending."""
    session = _session(tmp_path)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "a note")
    session.add_note(at=5.0, audio=b"x", frame_data_uri=_tiny_jpeg())

    assert not session.finished.is_set()
    handler_cls = review._handler(session)

    class _Fake(_FakeHandler):
        path = "/api/finish"

        def __init__(self):
            super().__init__(session)
            self.headers = {"Content-Length": "0"}

        def _send(self, status, body, content_type, extra=None):
            self.status, self.body = status, body

    fake = _Fake()
    handler_cls.do_POST(fake)

    assert fake.status == 200
    payload = json.loads(fake.body)
    assert payload["notes"] == 1
    assert payload["markdown"].endswith("feedback.md")
    assert (tmp_path / "feedback" / "feedback.md").exists()
    # The server watches this to shut itself down.
    assert session.finished.is_set()


def test_restarting_the_player_keeps_the_notes_already_filed(tmp_path: Path, monkeypatch) -> None:
    """`write()` replaces feedback.json wholesale. A session that started empty
    would erase every earlier note as soon as the next one was filed — and
    restarting is exactly what someone does when the tool has misbehaved."""
    session = _session(tmp_path)
    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "first pass")
    session.add_note(at=5.0, audio=b"x", frame_data_uri=_tiny_jpeg())

    resumed = review.ReviewSession(session.video, session.out_dir)
    assert [note["text"] for note in resumed.notes] == ["first pass"]

    monkeypatch.setattr(review, "transcribe_note", lambda *a, **k: "second pass")
    resumed.add_note(at=9.0, audio=b"y", frame_data_uri=_tiny_jpeg())

    saved = json.loads((session.out_dir / "feedback.json").read_text())["notes"]
    assert [note["text"] for note in saved] == ["first pass", "second pass"]


def test_an_unreadable_feedback_file_is_kept_not_overwritten(tmp_path: Path) -> None:
    session_dir = tmp_path / "feedback"
    session_dir.mkdir()
    (session_dir / "feedback.json").write_text("{ this is not json")
    video = tmp_path / "promo.mp4"
    video.write_bytes(b"\x00")

    session = review.ReviewSession(video, session_dir)

    assert session.notes == []
    assert (session_dir / "feedback.damaged.json").exists()


def test_critique_notes_replace_only_their_own(tmp_path) -> None:
    from clipcli.review import ReviewSession

    video = tmp_path / "promo.mp4"
    video.write_bytes(b"not really a video")
    session = ReviewSession(video)
    session.add_note(at=3.0, text="The logo is too small.")
    session.add_note(at=5.0, text="[fix · narration] Garbled word.", author="critique", severity="fix")

    assert session.remove_notes_by("critique") == 1
    assert [note["text"] for note in session.notes] == ["The logo is too small."]
    session.add_note(at=7.0, text="[blocker · terms] Forbidden term heard.", author="critique", severity="blocker")
    assert "_(critique)_" in session.as_markdown()


def test_parse_critique_filters_and_orders() -> None:
    import json

    from clipcli.critique import parse_critique_json

    payload = {
        "summary": "Nearly ready.",
        "issues": [
            {"at": 12.0, "severity": "polish", "category": "visual", "problem": "Slow push.", "fix": "Shorten."},
            {"at": 40.0, "severity": "blocker", "category": "terms", "problem": "Says AlayaCare.", "fix": "Re-record."},
            {"at": 999.0, "severity": "fix", "category": "audio", "problem": "Past the end.", "fix": "-"},
            {"at": 5.0, "severity": "weird", "category": "nope", "problem": "Coerced.", "fix": "x"},
        ],
    }

    summary, issues = parse_critique_json(json.dumps(payload), duration=60.0, min_severity="fix")

    assert summary == "Nearly ready."
    assert [(i["at"], i["severity"], i["category"]) for i in issues] == [(40.0, "blocker", "terms"), (5.0, "fix", "visual")]


def test_critique_drops_on_screen_findings_the_frames_do_not_show(tmp_path, monkeypatch) -> None:
    import json
    import types as pytypes

    from clipcli import critique

    asked: list[str] = []

    class Models:
        def generate_content(self, *, model, contents, config):
            prompt = contents[-1]
            asked.append(prompt)
            confirmed = "172 / 96" not in prompt
            return pytypes.SimpleNamespace(text=json.dumps({"confirmed": confirmed, "reason": "checked"}))

    client = pytypes.SimpleNamespace(models=Models())

    def fake_frame(video, output, at, **kw):
        output.write_bytes(b"png")
        return output

    monkeypatch.setattr(critique.ffmpeg, "extract_frame", fake_frame)
    issues = [
        {"at": 77.0, "severity": "fix", "category": "text", "problem": "Row shows 172 / 96.", "fix": "-"},
        {"at": 90.0, "severity": "fix", "category": "visual", "problem": "Chart has no axis labels.", "fix": "-"},
        {"at": 95.0, "severity": "fix", "category": "audio", "problem": "Music masks the voice.", "fix": "-"},
    ]

    kept, dropped = critique._verify_on_frames(client, tmp_path / "v.mp4", issues, tmp_path, model="m", duration=120.0)

    assert [i["at"] for i in kept] == [90.0, 95.0]
    assert [i["at"] for i in dropped] == [77.0]
    assert len(asked) == 2  # audio findings are not frame-checked
