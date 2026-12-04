"""
Tests for CLI Improvements: Audio Preprocessing (--input, .mpeg) and Pure Pyannote Diarization.

Verifies:
1. Audio Preprocessing CLI:
   - .mpeg format support in SUPPORTED_AUDIO_EXTENSIONS
   - Argument parsing with --input flag
   - Non-existent file error handling (returns non-zero exit code)
   - Unsupported extension error handling (returns non-zero exit code)
   - Single-file execution via AudioProcessor.process_recording
   - Preservation of batch mode when --input is omitted
2. Pure Speaker Diarization CLI (scripts/diarize_speaker.py):
   - Argument parsing (--input, --output-dir, --num-speakers)
   - Missing file error handling
   - Unsupported extension validation
   - Mocked PyannoteAPIClient diarization execution
   - Output JSON & TXT file creation in speaker_diarization_dir
   - Schema adherence (speaker_id, start, end, duration; NO text/STT/roles/KPIs)
   - PyannoteAPIError handling
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.audio.metadata import SUPPORTED_AUDIO_EXTENSIONS
from app.audio.processor import AudioFileReport
from app.diarization.pyannote_api_client import PyannoteAPIError, SpeakerTurn
from app.diarization.speaker_wise_transcriber import save_pure_diarization
import scripts.diarize_speaker as diarize_speaker_cli
import scripts.process_audio as process_audio_cli


# =============================================================================
# Task 1: Audio Preprocessing CLI Tests
# =============================================================================

def test_mpeg_in_supported_audio_extensions():
    """Verify that .mpeg is included in SUPPORTED_AUDIO_EXTENSIONS."""
    assert ".mpeg" in SUPPORTED_AUDIO_EXTENSIONS
    assert ".mp3" in SUPPORTED_AUDIO_EXTENSIONS
    assert ".wav" in SUPPORTED_AUDIO_EXTENSIONS


def test_process_audio_parse_args_input():
    """Verify that --input is parsed correctly by process_audio CLI."""
    with patch("sys.argv", ["process_audio.py", "--input", "input/recordings/KPI_testing2.mpeg"]):
        args = process_audio_cli.parse_args()
        assert args.input == "input/recordings/KPI_testing2.mpeg"
        assert args.input_dir is None


def test_process_audio_input_file_not_found(tmp_path: Path):
    """Verify that non-existent input file returns exit code 1."""
    missing_file = tmp_path / "non_existent.mpeg"
    with patch("sys.argv", ["process_audio.py", "--input", str(missing_file)]):
        with patch("scripts.process_audio.verify_ffmpeg_installation", return_value={"ffmpeg": "ok", "ffprobe": "ok"}):
            exit_code = process_audio_cli.main()
            assert exit_code == 1


def test_process_audio_unsupported_extension(tmp_path: Path):
    """Verify that unsupported file extension returns exit code 1."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("dummy text", encoding="utf-8")
    with patch("sys.argv", ["process_audio.py", "--input", str(txt_file)]):
        with patch("scripts.process_audio.verify_ffmpeg_installation", return_value={"ffmpeg": "ok", "ffprobe": "ok"}):
            exit_code = process_audio_cli.main()
            assert exit_code == 1


def test_process_audio_single_file_success(tmp_path: Path):
    """Verify successful processing of an individual .mpeg file via --input."""
    dummy_mpeg = tmp_path / "KPI_testing2.mpeg"
    dummy_mpeg.write_bytes(b"dummy mpeg bytes")
    out_dir = tmp_path / "output_processed"

    mock_report = AudioFileReport(
        original_filename="KPI_testing2.mpeg",
        processed_filename="KPI_testing2.wav",
        processing_status="SUCCESS",
        warnings=[],
        processing_errors=[],
    )

    with patch("sys.argv", ["process_audio.py", "--input", str(dummy_mpeg), "--output-dir", str(out_dir)]):
        with patch("scripts.process_audio.verify_ffmpeg_installation", return_value={"ffmpeg": "ok", "ffprobe": "ok"}):
            with patch("scripts.process_audio.AudioProcessor.process_recording", return_value=mock_report) as mock_proc:
                exit_code = process_audio_cli.main()
                assert exit_code == 0
                mock_proc.assert_called_once_with(dummy_mpeg.resolve(), output_dir=out_dir.resolve())


def test_process_audio_single_file_failure(tmp_path: Path):
    """Verify that if single file processing fails, exit code 1 is returned."""
    dummy_mpeg = tmp_path / "failing.mpeg"
    dummy_mpeg.write_bytes(b"dummy mpeg bytes")

    mock_report = AudioFileReport(
        original_filename="failing.mpeg",
        processed_filename=None,
        processing_status="FAILED",
        warnings=[],
        processing_errors=["ffmpeg error"],
    )

    with patch("sys.argv", ["process_audio.py", "--input", str(dummy_mpeg)]):
        with patch("scripts.process_audio.verify_ffmpeg_installation", return_value={"ffmpeg": "ok", "ffprobe": "ok"}):
            with patch("scripts.process_audio.AudioProcessor.process_recording", return_value=mock_report):
                exit_code = process_audio_cli.main()
                assert exit_code == 1


def test_process_audio_batch_mode_preserved(tmp_path: Path):
    """Verify that batch processing works as before when --input is not supplied."""
    with patch("sys.argv", ["process_audio.py", "--input-dir", str(tmp_path)]):
        with patch("scripts.process_audio.verify_ffmpeg_installation", return_value={"ffmpeg": "ok", "ffprobe": "ok"}):
            with patch("scripts.process_audio.AudioProcessor.discover_recordings", return_value=[]):
                exit_code = process_audio_cli.main()
                assert exit_code == 0


# =============================================================================
# Task 2: Pure Pyannote Diarization CLI Tests
# =============================================================================

def test_diarize_speaker_parse_args():
    """Verify CLI argument parsing for diarize_speaker.py."""
    args = diarize_speaker_cli.parse_args(["--input", "output/processed_audio/KPI_testing2.wav", "--num-speakers", "2"])
    assert args.input == "output/processed_audio/KPI_testing2.wav"
    assert args.num_speakers == 2
    assert args.output_dir is None


def test_diarize_speaker_missing_input_file(tmp_path: Path):
    """Verify missing audio file returns exit code 1."""
    missing_file = tmp_path / "missing.wav"
    exit_code = diarize_speaker_cli.main(["--input", str(missing_file)])
    assert exit_code == 1


def test_diarize_speaker_unsupported_extension(tmp_path: Path):
    """Verify unsupported file extension returns exit code 1."""
    bad_file = tmp_path / "recording.txt"
    bad_file.write_text("not audio", encoding="utf-8")
    exit_code = diarize_speaker_cli.main(["--input", str(bad_file)])
    assert exit_code == 1


def test_diarize_speaker_success_and_schema(tmp_path: Path):
    """Verify successful pure diarization with mocked client and validate output schema."""
    audio_file = tmp_path / "KPI_testing2.wav"
    audio_file.write_bytes(b"dummy wav data")
    out_dir = tmp_path / "diarized"

    mock_turns = [
        SpeakerTurn(speaker_id="SPEAKER_00", start=1.5, end=4.2),
        SpeakerTurn(speaker_id="SPEAKER_01", start=4.5, end=8.0),
        SpeakerTurn(speaker_id="SPEAKER_00", start=8.2, end=10.0),
    ]

    with patch("scripts.diarize_speaker.PyannoteAPIClient") as mock_client_cls:
        instance = MagicMock()
        instance.diarize_file.return_value = mock_turns
        instance.model = "pyannote/speaker-diarization-community-1"
        instance.endpoint_url = "http://122.170.2.205:7092/diarize"
        mock_client_cls.return_value = instance

        with patch("scripts.diarize_speaker.get_audio_duration", return_value=10.0):
            exit_code = diarize_speaker_cli.main([
                "--input", str(audio_file),
                "--output-dir", str(out_dir),
                "--num-speakers", "2",
            ])

            assert exit_code == 0
            instance.diarize_file.assert_called_once_with(audio_file.resolve(), num_speakers=2)

    # Verify JSON output
    json_path = out_dir / "KPI_testing2.json"
    txt_path = out_dir / "KPI_testing2.txt"

    assert json_path.is_file()
    assert txt_path.is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Validate Schema
    assert data["recording_id"] == "KPI_testing2"
    assert data["source_file"] == "KPI_testing2.wav"
    assert data["duration"] == 10.0
    assert data["num_speakers_detected"] == 2
    assert data["num_speakers_requested"] == 2
    assert data["diarization_provider"] == "pyannote_community_1_api"
    assert data["total_segments"] == 3
    assert len(data["segments"]) == 3

    # Ensure segments have only diarization data and NO text / roles / KPIs
    for seg in data["segments"]:
        assert "segment_id" in seg
        assert "speaker_id" in seg
        assert "start" in seg
        assert "end" in seg
        assert "duration" in seg
        assert "text" not in seg
        assert "role" not in seg
        assert "kpi" not in seg

    # Validate TXT companion file
    txt_content = txt_path.read_text(encoding="utf-8")
    assert "RECORDING: KPI_testing2" in txt_content
    assert "SPEAKERS DETECTED: 2" in txt_content
    assert "SPEAKER_00" in txt_content
    assert "SPEAKER_01" in txt_content


def test_diarize_speaker_api_error(tmp_path: Path):
    """Verify PyannoteAPIError is handled and returns exit code 1."""
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"dummy")

    with patch("scripts.diarize_speaker.PyannoteAPIClient") as mock_client_cls:
        instance = MagicMock()
        instance.diarize_file.side_effect = PyannoteAPIError("Remote server 500 error")
        mock_client_cls.return_value = instance

        exit_code = diarize_speaker_cli.main(["--input", str(audio_file)])
        assert exit_code == 1


def test_save_pure_diarization_function(tmp_path: Path):
    """Verify standalone save_pure_diarization function."""
    turns = [
        SpeakerTurn(speaker_id="SPEAKER_00", start=0.0, end=2.0),
    ]
    json_path, txt_path = save_pure_diarization(
        speaker_turns=turns,
        recording_id="TEST_REC",
        source_file="TEST_REC.wav",
        total_duration=2.0,
        output_dir=tmp_path,
    )
    assert json_path.is_file()
    assert txt_path.is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["recording_id"] == "TEST_REC"
    assert len(data["segments"]) == 1
    assert data["segments"][0]["duration"] == 2.0
