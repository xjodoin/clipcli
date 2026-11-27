"""A review player: watch the cut, speak a note, get a file that names the scene.

Feedback on a film is expensive to act on because it arrives detached from the
film. "The text at the bottom is too big" costs a round trip to work out which
shot, and then another to work out which file made that shot. This closes both:
a note is stamped with the timestamp, matched to the scene through the render's
timing manifest, given the frame the reviewer was looking at, and transcribed —
so it lands as *scene 20, motion/scenes/plan-sync.html* rather than as a comment.

    clipcli review out/video/promo.mp4

Notes accumulate in `feedback/` beside the video: a JSON file to act on, a
Markdown file to read, and a JPEG per note. Audio is transcribed locally with
WhisperX; commentary about an unreleased film should not need a cloud round trip,
and the reviewers here speak French, which local models handle without a language
setting.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import traceback
import webbrowser
from datetime import datetime, timezone
from email.parser import BytesParser
from email.policy import default as default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import ffmpeg

_ASSETS = Path(__file__).parent / "assets" / "review"

#: Local, because a note about an unreleased film shouldn't leave the machine.
DEFAULT_WHISPER_MODEL = "small"

#: How much of the film one open-ended range request delivers. Big enough that
#: playback never starves, small enough that a seek abandons little.
VIDEO_CHUNK = 4 << 20


class ReviewError(RuntimeError):
    pass


def player_html() -> str:
    return (_ASSETS / "player.html").read_text(encoding="utf-8")


def timing_for(video: Path) -> dict[str, Any] | None:
    """The render's timing manifest, if this video came from clipcli.

    Without it the player still records notes; it just can't say which scene —
    and a note that can't name a scene is a note someone has to go find.
    """
    manifest = video.parent / "promo-timing.json"
    if not manifest.exists():
        return None
    try:
        return json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def scene_at(timing: dict[str, Any] | None, at: float) -> dict[str, Any] | None:
    for scene in (timing or {}).get("scenes", []):
        if scene["start"] <= at < scene["end"]:
            return scene
    return None


#: One loaded model, reused for every note in the session. Loading `small` costs
#: the better part of a minute; paying that per note would make the tool useless
#: for the thing it is for — a run of quick reactions while watching.
_MODELS: dict[tuple[str, str | None], object] = {}
_MODEL_LOCK = threading.Lock()
_TRANSCRIBE_LOCK = threading.Lock()


def load_model(model: str = DEFAULT_WHISPER_MODEL, language: str | None = None):
    """Load (once) the WhisperX model the notes are transcribed with."""
    from .transcribe import resolve_whisperx_device

    key = (model, language)
    with _MODEL_LOCK:
        if key not in _MODELS:
            import whisperx

            device = resolve_whisperx_device("auto")
            _MODELS[key] = whisperx.load_model(
                model,
                device,
                # int8 on CPU is what makes a note transcribe in a second or two.
                compute_type="int8" if device == "cpu" else "float16",
                language=language,
            )
        return _MODELS[key]


def transcribe_note(audio: Path, *, model: str = DEFAULT_WHISPER_MODEL, language: str | None = None) -> str:
    """Turn a spoken note into text.

    No alignment and no diarization: a voice note needs the words, not word-level
    timings, and skipping that stage is most of the speed. An empty string is a
    usable answer — the audio is kept either way, and a failed transcription must
    never lose the take.
    """
    try:
        import whisperx

        loaded = load_model(model, language)
        # One note at a time. The server is threaded, two notes in quick
        # succession land on two threads, and the underlying model is not
        # re-entrant — which surfaces as one note failing for no visible reason.
        with _TRANSCRIBE_LOCK:
            result = loaded.transcribe(whisperx.load_audio(str(audio)), batch_size=8)
        return " ".join(segment.get("text", "").strip() for segment in result.get("segments", [])).strip()
    except Exception as exc:  # noqa: BLE001 - a bad take can't take the server down
        print(f"[review] transcription failed: {exc}")
        return ""


class ReviewSession:
    """Everything one review of one cut accumulates, and how it is written out."""

    def __init__(
        self,
        video: Path,
        out_dir: Path | None = None,
        *,
        model: str = DEFAULT_WHISPER_MODEL,
        language: str | None = None,
    ) -> None:
        self.video = video.expanduser().resolve()
        if not self.video.exists():
            raise ReviewError(f"No video at {self.video}")
        self.timing = timing_for(self.video)
        self.out_dir = (out_dir or self.video.parent / "feedback").expanduser().resolve()
        self.frames_dir = self.out_dir / "frames"
        self.model = model
        self.language = language
        self.lock = threading.Lock()
        # Pick up an earlier session rather than starting blank. `write()`
        # replaces feedback.json wholesale, so a restart that began empty would
        # erase every note the moment the next one was filed — and restarting is
        # exactly what someone does when the tool misbehaves.
        self.notes: list[dict[str, Any]] = self._load_existing()
        #: Set when the reviewer presses Finish, so the server can stop itself.
        self.finished = threading.Event()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)

    # -- capture ---------------------------------------------------------
    def add_note(
        self,
        *,
        at: float,
        audio: bytes = b"",
        frame_data_uri: str = "",
        text: str = "",
        author: str = "reviewer",
        severity: str | None = None,
    ) -> dict[str, Any]:
        """File one note. `audio` is transcribed; `text` is taken as written —
        a mic is the fast path, not the only one."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        slug = f"{stamp}-{_timecode(at).replace(':', 'm')}s"
        if author != "reviewer":
            slug = f"{author}-{slug}-{int(round(at * 100))}"
        audio_path = None
        if audio:
            audio_path = self.out_dir / "audio" / f"{slug}.webm"
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            audio_path.write_bytes(audio)

        frame_path = None
        if frame_data_uri:
            frame_path = self.frames_dir / f"{slug}.jpg"
            _write_data_uri(frame_data_uri, frame_path)

        # The scene is resolved server-side against the manifest, so a note is
        # trustworthy even if the page was left open across a re-render.
        scene = scene_at(self.timing, at)
        note = {
            "id": slug,
            "at": round(at, 2),
            "timecode": _timecode(at),
            "text": text.strip() or (
                transcribe_note(audio_path, model=self.model, language=self.language)
                if audio_path
                else ""
            ),
            "scene": scene,
            "frame": str(frame_path.relative_to(self.out_dir)) if frame_path else None,
            "frame_url": f"/frames/{frame_path.name}" if frame_path else None,
            "audio": str(audio_path.relative_to(self.out_dir)) if audio_path else None,
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "author": author,
            "severity": severity,
        }
        with self.lock:
            self.notes.append(note)
            self.notes.sort(key=lambda item: item["at"])
            self.write()
        return note

    def remove_note(self, note_id: str) -> bool:
        """Drop a note and everything it wrote.

        A misfired recording — the wrong moment, a cough, a sentence restarted —
        is common enough that having to hand-edit the JSON afterwards would send
        people back to writing comments in a document.
        """
        with self.lock:
            for index, note in enumerate(self.notes):
                if note.get("id") != note_id:
                    continue
                for key in ("frame", "audio"):
                    if note.get(key):
                        (self.out_dir / note[key]).unlink(missing_ok=True)
                self.notes.pop(index)
                self.write()
                return True
        return False

    def remove_notes_by(self, author: str) -> int:
        """Drop every note one author filed — how a machine pass replaces its own
        earlier findings without touching anything a person said."""
        with self.lock:
            keep, drop = [], []
            for note in self.notes:
                (drop if note.get("author", "reviewer") == author else keep).append(note)
            for note in drop:
                for key in ("frame", "audio"):
                    if note.get(key):
                        (self.out_dir / note[key]).unlink(missing_ok=True)
            self.notes = keep
            if drop:
                self.write()
            return len(drop)

    def _load_existing(self) -> list[dict[str, Any]]:
        existing = self.out_dir / "feedback.json"
        if not existing.exists():
            return []
        try:
            notes = json.loads(existing.read_text(encoding="utf-8")).get("notes", [])
        except json.JSONDecodeError:
            # Keep the unreadable file rather than overwriting it: whatever is in
            # there took someone's time to say.
            damaged = existing.with_suffix(".damaged.json")
            existing.replace(damaged)
            print(f"[review] {existing.name} was unreadable; kept as {damaged.name}")
            return []
        if notes:
            print(f"[review] continuing an earlier session — {len(notes)} note(s) already filed")
        return notes

    # -- output ----------------------------------------------------------
    def write(self) -> tuple[Path, Path]:
        payload = {
            "video": str(self.video),
            "title": (self.timing or {}).get("title", self.video.stem),
            "duration": (self.timing or {}).get("duration"),
            "notes": self.notes,
        }
        json_path = self.out_dir / "feedback.json"
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        markdown_path = self.out_dir / "feedback.md"
        markdown_path.write_text(self.as_markdown(), encoding="utf-8")
        return json_path, markdown_path

    def as_markdown(self) -> str:
        """Grouped by scene, not by time.

        Five notes about the same diagram are one piece of work, and reading them
        together is what makes that obvious. Each group leads with the file to
        open, so the document is a work list rather than a transcript.
        """
        title = (self.timing or {}).get("title", self.video.stem)
        lines = [
            f"# Feedback — {title}",
            "",
            f"`{self.video}`  ·  {len(self.notes)} note{'' if len(self.notes) == 1 else 's'}"
            f"  ·  {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "",
        ]
        groups: dict[str, list[dict[str, Any]]] = {}
        for note in self.notes:
            scene = note.get("scene") or {}
            key = f"{scene.get('index', 0):03d}" if scene else "999"
            groups.setdefault(key, []).append(note)

        for key in sorted(groups):
            notes = groups[key]
            scene = notes[0].get("scene") or {}
            if scene:
                lines.append(f"## Scene {scene['index']} — `{scene.get('asset', '')}`")
                span = f"{_timecode(scene['start'])}–{_timecode(scene['end'])}"
                lines.append(f"*{span} · {scene.get('asset_kind', '')}*")
                if scene.get("vo"):
                    lines.append(f"> {scene['vo']}")
            else:
                lines.append("## Unmatched — no scene at this timestamp")
            lines.append("")
            for note in notes:
                text = note["text"] or "_(not transcribed — see the audio file)_"
                by = "" if note.get("author", "reviewer") == "reviewer" else f" _({note['author']})_"
                lines.append(f"- **{note['timecode']}**{by} — {text}")
                if note.get("frame"):
                    lines.append(f"  ![frame]({note['frame']})")
            lines.append("")
        return "\n".join(lines)


def _timecode(seconds: float) -> str:
    total = int(round(seconds))
    return f"{total // 60}:{total % 60:02d}"


def _write_data_uri(data_uri: str, output: Path) -> Path:
    _, _, payload = data_uri.partition(",")
    output.write_bytes(base64.b64decode(payload))
    return output


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


def _handler(session: ReviewSession):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # noqa: A003 - quiet by default
            pass

        def handle_one_request(self) -> None:
            """A seek abandons an in-flight range; that is normal, not an error.

            Left alone, each one prints a ConnectionResetError traceback, which
            buries the transcriptions the reviewer is actually watching for.
            """
            try:
                super().handle_one_request()
            except (ConnectionResetError, BrokenPipeError):
                self.close_connection = True

        def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            """Some players probe with HEAD before they will touch the media."""
            if self.path.startswith("/video"):
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(session.video.stat().st_size))
                self.end_headers()
            else:
                self._send(200, b"", "text/plain")

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            if self.path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path in ("/", "/index.html"):
                self._send(200, player_html().encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/session":
                payload = {
                    "video_url": "/video",
                    "timing": session.timing,
                    "out_dir": str(session.out_dir),
                    "notes": session.notes,
                }
                self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
            elif self.path.startswith("/video"):
                self._serve_video()
            elif self.path.startswith("/frames/"):
                # So a note keeps its thumbnail when the page is reloaded.
                frame = session.frames_dir / Path(self.path).name
                if frame.exists():
                    self._send(200, frame.read_bytes(), "image/jpeg")
                else:
                    self._send(404, b"no frame", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")

        def _serve_video(self) -> None:
            """Serve the cut in bounded ranges.

            Two things a naive file server gets wrong here, both of which look
            like "this video is corrupt" in the browser rather than like a server
            bug. First, an open-ended `Range: bytes=0-` answered with the whole
            file means every seek aborts a hundred-megabyte transfer mid-flight;
            capping the span is what real media servers do, and the browser just
            asks for the next piece. Second, when the client *does* abort, the
            connection has unsent body left on it — reusing it (HTTP/1.1 keeps it
            alive by default) feeds the tail of one response into the head of the
            next, and the decoder sees garbage.
            """
            size = session.video.stat().st_size
            start, end = 0, size - 1
            status = 200
            header_range = self.headers.get("Range")
            if header_range:
                match = re.match(r"bytes=(\d*)-(\d*)", header_range)
                if match:
                    if match.group(1):
                        start = int(match.group(1))
                    if match.group(2):
                        end = min(int(match.group(2)), size - 1)
                    else:
                        end = min(start + VIDEO_CHUNK - 1, size - 1)
                    status = 206
            if start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            length = max(0, end - start + 1)
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with session.video.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        # The reviewer seeked away mid-chunk. The response is now
                        # short of its Content-Length, so this connection can
                        # never be reused — say so instead of poisoning the next
                        # request on it.
                        self.close_connection = True
                        return
                    remaining -= len(chunk)

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            if self.path not in ("/api/note", "/api/delete", "/api/finish"):
                self._send(404, b"not found", "text/plain")
                return
            if self.path == "/api/finish":
                # The review has to be endable from the page. Whoever is watching
                # may not have the terminal this was launched from — and telling
                # someone to go find a process to kill is not an ending.
                json_path, markdown_path = session.write()
                payload = {
                    "notes": len(session.notes),
                    "json": str(json_path),
                    "markdown": str(markdown_path),
                    "out_dir": str(session.out_dir),
                }
                self._send(200, json.dumps(payload).encode(), "application/json")
                session.finished.set()
                return
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            fields = _parse_multipart(body, self.headers.get("Content-Type", ""))
            if self.path == "/api/delete":
                removed = session.remove_note(fields.get("id", b"").decode())
                self._send(200, json.dumps({"removed": removed}).encode(), "application/json")
                return
            try:
                note = session.add_note(
                    at=float(fields.get("at", b"0").decode() or 0),
                    audio=fields.get("audio", b""),
                    frame_data_uri=fields.get("frame", b"").decode("utf-8", "ignore"),
                    text=fields.get("text", b"").decode("utf-8", "ignore"),
                )
            except Exception as exc:  # noqa: BLE001 - report, don't drop the session
                # Print it: a note that fails silently on the server is exactly
                # as lost as one that fails silently in the browser.
                traceback.print_exc()
                self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode(), "application/json")
                return
            print(f"[review] {note['timecode']}  {note['text'] or '(no transcript)'}")
            self._send(200, json.dumps(note).encode("utf-8"), "application/json")

    return Handler


def _parse_multipart(body: bytes, content_type: str) -> dict[str, bytes]:
    """Pull the named parts out of a multipart POST, with stdlib only."""
    message = BytesParser(policy=default_policy).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
    )
    fields: dict[str, bytes] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            fields[str(name)] = part.get_payload(decode=True) or b""
    return fields


def serve(
    video: Path,
    *,
    port: int = 8731,
    out_dir: Path | None = None,
    model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    open_browser: bool = True,
) -> ReviewSession:
    """Run the review player until interrupted, then leave the feedback behind."""
    ffmpeg.ensure_ffmpeg()
    session = ReviewSession(video, out_dir, model=model, language=language)
    server = ThreadingHTTPServer(("127.0.0.1", port), _handler(session))
    url = f"http://127.0.0.1:{port}/"
    scenes = len((session.timing or {}).get("scenes", []))
    print(f"Reviewing {session.video.name}" + (f" — {scenes} scenes mapped" if scenes else " — no timing manifest, notes won't name a scene"))
    print(f"  {url}   (space records a note; ctrl-c when done)")
    print(f"  writing to {session.out_dir}")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    # Load the transcription model now, in the background: the reviewer is
    # watching for a minute before the first note, and that is free time.
    threading.Thread(target=lambda: load_model(model, language), daemon=True).start()
    # Stop when the page says the review is done, or on ctrl-c — whichever the
    # reviewer reaches for.
    threading.Thread(
        target=lambda: (session.finished.wait(), server.shutdown()),
        daemon=True,
    ).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        json_path, markdown_path = session.write()
        print(f"\n{len(session.notes)} note(s)\n  {json_path}\n  {markdown_path}")
    return session
