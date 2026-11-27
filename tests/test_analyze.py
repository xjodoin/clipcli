"""Structured video understanding: the whole-video pass, cut snapping, and the frame fallback."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from clipcli.analyze import (
    _Sample,
    detect_shots,
    parse_analysis_json,
    parse_video_analysis_json,
    select_carriers,
    analyze_video,
)
from clipcli.models import Moment, ShotAnalysis, SpeechSegment, VideoAnalysis


def _two_color_video(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=160x120:d=1.2:r=12",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=160x120:d=1.2:r=12",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1[v]",
            "-map",
            "[v]",
            str(path),
        ],
        check=True,
    )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_detect_shots_finds_the_color_cut(tmp_path: Path) -> None:
    video = tmp_path / "cut.mp4"
    _two_color_video(video)

    shots, samples = detect_shots(video)

    assert len(shots) == 2
    assert abs(shots[0][1] - 1.2) < 0.5
    assert shots[1][0] == shots[0][1]
    assert samples  # the histogram samples feed carrier selection


def test_select_carriers_evicts_the_redundant_neighbour() -> None:
    import numpy as np

    samples = [
        _Sample(at=1.0, hist=np.array([1.0, 0.0])),
        _Sample(at=3.0, hist=np.array([1.0, 0.0])),
        _Sample(at=5.0, hist=np.array([0.0, 1.0])),
    ]
    shots = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]

    carriers = select_carriers(shots, samples, budget=2)

    # Shots 1 and 2 look identical; the distinct shot 3 must survive eviction.
    assert [carrier.shot for carrier in carriers] == [1, 2]


def test_select_carriers_samples_inside_long_shots() -> None:
    import numpy as np

    samples = [_Sample(at=0.0, hist=np.array([1.0, 0.0]))]

    carriers = select_carriers([(0.0, 18.0)], samples, budget=8)

    assert [carrier.at for carrier in carriers] == [3.0, 9.0, 15.0]


def test_parse_analysis_json_merges_onto_detected_shots() -> None:
    shots = [(0.0, 4.0), (4.0, 9.0), (9.0, 12.0)]
    payload = {
        "summary": "A product launch keynote.",
        "topics": ["health tech"],
        "language": "fr",
        "shots": [
            {"index": 1, "description": "Speaker on stage.", "people": True, "visual_score": 4},
            {"index": 3, "description": "Product close-up.", "on_screen_text": "TAKECARE", "visual_score": 9},
        ],
    }

    analysis = parse_analysis_json(f"```json\n{json.dumps(payload)}\n```", shots)

    assert analysis.summary == "A product launch keynote."
    assert analysis.language == "fr"
    assert len(analysis.shots) == 3
    # Boundaries are ours; descriptions are the model's.
    assert analysis.shots[0].start == 0.0 and analysis.shots[0].end == 4.0
    assert analysis.shots[0].people is True
    assert analysis.shots[1].description == ""  # undescribed, not an error
    assert analysis.shots[2].on_screen_text == "TAKECARE"
    assert analysis.shots[2].visual_score == 5  # clamped


def test_analysis_prompt_block_lists_scored_shots() -> None:
    analysis = VideoAnalysis(
        summary="A keynote.",
        shots=[
            ShotAnalysis(start=0.0, end=4.0, description="Speaker on stage.", visual_score=2),
            ShotAnalysis(start=4.0, end=9.0, description="Demo screen.", on_screen_text="v2.0", visual_score=5),
        ],
    )

    block = analysis.as_prompt_block()

    assert "Video summary: A keynote." in block
    assert "[0.0s - 4.0s] (visual 2/5) Speaker on stage." in block
    assert '(visual 5/5) Demo screen. | on-screen text: "v2.0"' in block


def test_analysis_prompt_block_carries_speech_and_moments() -> None:
    analysis = VideoAnalysis(
        shots=[ShotAnalysis(start=0.0, end=4.0, description="Stage.")],
        speech=[SpeechSegment(start=0.5, end=3.2, speaker="Pierre Bérubé", text="On est là.")],
        moments=[Moment(start=0.5, end=3.2, why="Clear mission statement.")],
    )

    block = analysis.as_prompt_block()

    assert "[0.5s - 3.2s] Pierre Bérubé: On est là." in block
    assert "Strongest moments:" in block and "Clear mission statement." in block


def test_as_transcript_turns_heard_speech_into_segments() -> None:
    analysis = VideoAnalysis(
        language="fr",
        speech=[
            SpeechSegment(start=1.0, end=4.0, speaker="S1", text=" Bonjour. "),
            SpeechSegment(start=5.0, end=6.0, speaker="", text="   "),
        ],
    )

    transcript = analysis.as_transcript()

    assert transcript is not None and transcript.language == "fr"
    assert [(s.text, s.speaker) for s in transcript.segments] == [("Bonjour.", "S1")]
    assert VideoAnalysis().as_transcript() is None


def test_parse_video_analysis_snaps_clamps_and_drops() -> None:
    payload = {
        "summary": "A launch.",
        "language": "fr",
        "shots": [
            {"start": 0.0, "end": 6.3, "description": "Wide.", "visual_score": 4},
            {"start": 6.3, "end": 12.0, "description": "Close.", "visual_score": 9},
            {"start": 12.0, "end": 31.0, "description": "Overruns the end.", "visual_score": 3},
            {"start": 40.0, "end": 44.0, "description": "Past the end.", "visual_score": 3},
        ],
        "speech": [
            {"start": 1.0, "end": 5.0, "speaker": "Ana", "text": "Bonjour."},
            {"start": 35.0, "end": 39.0, "speaker": "Ana", "text": "Hallucinated."},
        ],
        "moments": [{"start": 6.3, "end": 12.0, "why": "Product reveal."}],
    }

    analysis = parse_video_analysis_json(json.dumps(payload), duration=30.0, cuts=[6.7, 10.0])

    assert analysis.method == "video"
    # 6.3 is within a second of the detected cut at 6.7: the cut wins.
    assert [(s.start, s.end) for s in analysis.shots] == [(0.0, 6.7), (6.7, 12.0), (12.0, 30.0)]
    assert analysis.shots[1].visual_score == 5
    assert [s.text for s in analysis.speech] == ["Bonjour."]
    assert analysis.moments[0].why == "Product reveal."


def test_analyze_video_returns_the_cached_analysis(tmp_path: Path) -> None:
    cached = VideoAnalysis(
        summary="cached", method="video", model="gemini-4-hydrogen",
        shots=[ShotAnalysis(start=0.0, end=2.0)],
    )
    (tmp_path / "analysis.json").write_text(cached.model_dump_json())

    # No API key, no network, no decoding: the cache answers first.
    analysis = analyze_video(tmp_path / "missing.mp4", tmp_path)

    assert analysis.summary == "cached"


def test_analyze_video_ignores_a_cache_from_another_model(tmp_path: Path, monkeypatch) -> None:
    cached = VideoAnalysis(summary="old", method="video", model="gemini-3.8-flash")
    (tmp_path / "analysis.json").write_text(cached.model_dump_json())
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # A stale cache must not answer, so this reaches the key check.
    with pytest.raises(Exception, match="GEMINI_API_KEY"):
        analyze_video(tmp_path / "missing.mp4", tmp_path, model="gemini-4-hydrogen")


def test_build_promo_prompt_grounds_on_the_shot_map() -> None:
    from clipcli.gemini import _build_promo_prompt

    analysis = VideoAnalysis(
        summary="A keynote.",
        shots=[ShotAnalysis(start=0.0, end=4.0, description="Speaker on stage.", visual_score=4)],
    )

    prompt = _build_promo_prompt(
        None, duration=30.0, scenes=6, language="fr", with_video=False, analysis=analysis
    )

    assert "watched and listened to" in prompt
    assert "Speaker on stage." in prompt
    assert "align scene starts with" in prompt and "the mapped shot boundaries" in prompt


def test_clip_prompt_grounds_on_the_understanding() -> None:
    from clipcli.gemini import _build_prompt
    from clipcli.models import Transcript, TranscriptSegment

    transcript = Transcript(segments=[TranscriptSegment(text="Bonjour.", start=0.0, end=2.0)])
    analysis = VideoAnalysis(moments=[Moment(start=0.0, end=2.0, why="Warm open.")])

    with_analysis = _build_prompt(transcript, clips=2, min_seconds=15, max_seconds=60, analysis=analysis)
    without = _build_prompt(transcript, clips=2, min_seconds=15, max_seconds=60)

    assert "Warm open." in with_analysis and "favour the strongest moments" in with_analysis
    assert "favour the strongest moments" not in without
    assert "Bonjour." in without
