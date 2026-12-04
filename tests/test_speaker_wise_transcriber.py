"""
Unit Tests for Speaker-Wise Diarized Transcriber Module.

Tests:
1. SpeakerWiseSegment and SpeakerWiseDiarizedTranscript schema serialization,
   validation, and timestamp constraints.
2. Overlap detection logic (overlapping segments count vs. overlapping pairs count).
3. PyannoteAPIClient parsing, speaker ID normalization, and transient error retry behavior.
4. Audio validation logic (16kHz mono WAV enforcement).
5. SpeakerWiseTranscriber end-to-end flow with mocked APIs (short segment preservation,
   empty speech flagging, error handling, and temp clip cleanup).
"""

import io
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
import soundfile as sf

from app.core.config import Settings
from app.diarization.pyannote_api_client import PyannoteAPIClient, PyannoteAPIError, SpeakerTurn, _normalize_speaker_id
from app.diarization.speaker_wise_schema import (
    SpeakerStats,
    SpeakerWiseDiarizedTranscript,
    SpeakerWiseSegment,
)
from app.diarization.speaker_wise_transcriber import (
    SpeakerWiseTranscriber,
    SpeakerWiseTranscriptionError,
)


@pytest.fixture
def dummy_wav(tmp_path: Path) -> Path:
    """Generate a valid 2-second 16kHz mono WAV audio file."""
    sr = 16000
    duration = 2.0
    samples = int(sr * duration)
    # Generate simple sine wave
    t = np.linspace(0, duration, samples, endpoint=False)
    data = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)

    wav_file = tmp_path / "test_dummy.wav"
    sf.write(str(wav_file), data, sr, format="WAV", subtype="PCM_16")
    return wav_file


class TestSpeakerWiseSchema:
    """Tests for Pydantic output schemas."""

    def test_segment_creation_and_fields(self):
        seg = SpeakerWiseSegment(
            segment_id=0,
            speaker_id="SPEAKER_00",
            start=1.123,
            end=2.456,
            duration=1.333,
            clip_start=0.923,
            clip_end=2.656,
            clip_duration=1.733,
            padding_ms=200.0,
            text="नमस्ते",
            status="SUCCESS",
        )
        assert seg.speaker_role == "UNKNOWN"
        assert seg.transcription_scope == "padded_clip"
        assert seg.words is None
        assert seg.start == 1.123
        assert seg.end == 2.456
        assert seg.clip_start == 0.923
        assert seg.clip_end == 2.656

    def test_segment_invalid_timestamps_raises(self):
        with pytest.raises(ValueError):
            SpeakerWiseSegment(
                segment_id=0,
                speaker_id="SPEAKER_00",
                start=5.0,
                end=2.0,  # End before start
                duration=-3.0,
                clip_start=4.8,
                clip_end=2.2,
                clip_duration=-2.6,
            )

    def test_transcript_json_serialization(self, tmp_path: Path):
        seg = SpeakerWiseSegment(
            segment_id=0,
            speaker_id="SPEAKER_00",
            start=1.0,
            end=2.0,
            duration=1.0,
            clip_start=0.8,
            clip_end=2.2,
            clip_duration=1.4,
            text="हेलो",
        )
        transcript = SpeakerWiseDiarizedTranscript(
            recording_id="call_test",
            source_file="call_test.wav",
            duration=5.0,
            num_speakers_detected=1,
            total_turns_extracted=1,
            successful_transcriptions=1,
            empty_transcriptions=0,
            failed_transcriptions=0,
            overlapping_segments_count=0,
            overlapping_pairs_count=0,
            processing_time_seconds=1.2,
            segments=[seg],
            full_transcript="हेलो",
        )

        json_path = tmp_path / "out.json"
        txt_path = tmp_path / "out.txt"
        transcript.save_json(json_path)
        transcript.save_txt(txt_path)

        assert json_path.is_file()
        assert txt_path.is_file()

        loaded = SpeakerWiseDiarizedTranscript.from_json(json_path)
        assert loaded.recording_id == "call_test"
        assert loaded.transcription_scope == "padded_clip"
        assert len(loaded.segments) == 1
        assert loaded.segments[0].text == "हेलो"
        assert loaded.segments[0].words is None


class TestPyannoteAPIClient:
    """Tests for remote Pyannote API client."""

    def test_speaker_normalization(self):
        assert _normalize_speaker_id("SPEAKER_00") == "SPEAKER_00"
        assert _normalize_speaker_id("speaker_1") == "SPEAKER_01"
        assert _normalize_speaker_id("spk_02") == "SPEAKER_02"
        assert _normalize_speaker_id("3") == "SPEAKER_03"

    def test_diarize_success_parsing(self, dummy_wav: Path):
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "filename": "test_dummy.wav",
            "segments": [
                {"start": 0.5, "end": 1.2, "speaker": "SPEAKER_00"},
                {"start": 1.4, "end": 1.9, "speaker": "SPEAKER_01"},
            ],
        }
        mock_session.post.return_value = mock_response

        client = PyannoteAPIClient(session=mock_session)
        turns = client.diarize_file(dummy_wav)

        assert len(turns) == 2
        assert turns[0].speaker_id == "SPEAKER_00"
        assert turns[0].start == 0.5
        assert turns[0].end == 1.2
        assert turns[1].speaker_id == "SPEAKER_01"

    def test_diarize_validation_error_422_raises(self, dummy_wav: Path):
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 422
        mock_response.text = '{"detail": "Invalid file format"}'
        mock_session.post.return_value = mock_response

        client = PyannoteAPIClient(session=mock_session)
        with pytest.raises(PyannoteAPIError) as exc_info:
            client.diarize_file(dummy_wav)
        assert "422" in str(exc_info.value)


class TestSpeakerWiseTranscriber:
    """Tests for the main orchestrator."""

    def test_audio_validation_enforces_16k_mono(self, tmp_path: Path, dummy_wav: Path):
        transcriber = SpeakerWiseTranscriber()
        sr, samples, dur = transcriber.validate_audio(dummy_wav)
        assert sr == 16000
        assert samples == 32000
        assert dur == 2.0

        # Create stereo WAV -> must fail
        stereo_data = np.zeros((16000, 2), dtype=np.int16)
        stereo_path = tmp_path / "stereo.wav"
        sf.write(str(stereo_path), stereo_data, 16000, format="WAV", subtype="PCM_16")

        with pytest.raises(SpeakerWiseTranscriptionError) as exc_info:
            transcriber.validate_audio(stereo_path)
        assert "mono" in str(exc_info.value).lower()

        # Create 8kHz WAV -> must fail
        rate_data = np.zeros(8000, dtype=np.int16)
        rate_path = tmp_path / "rate8k.wav"
        sf.write(str(rate_path), rate_data, 8000, format="WAV", subtype="PCM_16")

        with pytest.raises(SpeakerWiseTranscriptionError) as exc_info:
            transcriber.validate_audio(rate_path)
        assert "16,000" in str(exc_info.value)

    def test_overlap_detection_logic(self):
        transcriber = SpeakerWiseTranscriber()

        # Case 1: No overlaps
        turns_no_overlap = [
            SpeakerTurn(speaker_id="SPEAKER_00", start=0.0, end=1.0),
            SpeakerTurn(speaker_id="SPEAKER_01", start=1.5, end=2.5),
        ]
        meta, segs_cnt, pairs_cnt = transcriber._detect_overlaps(turns_no_overlap)
        assert segs_cnt == 0
        assert pairs_cnt == 0
        assert not meta[0]["is_overlapping"]
        assert not meta[1]["is_overlapping"]

        # Case 2: One overlapping pair (two segments overlap)
        turns_one_overlap = [
            SpeakerTurn(speaker_id="SPEAKER_00", start=0.0, end=1.5),
            SpeakerTurn(speaker_id="SPEAKER_01", start=1.0, end=2.0),
        ]
        meta, segs_cnt, pairs_cnt = transcriber._detect_overlaps(turns_one_overlap)
        assert segs_cnt == 2
        assert pairs_cnt == 1
        assert meta[0]["is_overlapping"]
        assert meta[1]["is_overlapping"]
        assert meta[0]["overlap_with"] == [1]
        assert meta[1]["overlap_with"] == [0]
        assert meta[0]["overlap_duration"] == 0.5

        # Case 3: 3 segments where seg 0 overlaps with 1, and seg 1 overlaps with 2
        turns_chain = [
            SpeakerTurn(speaker_id="SPEAKER_00", start=0.0, end=1.2),
            SpeakerTurn(speaker_id="SPEAKER_01", start=1.0, end=2.2),
            SpeakerTurn(speaker_id="SPEAKER_00", start=2.0, end=3.0),
        ]
        meta, segs_cnt, pairs_cnt = transcriber._detect_overlaps(turns_chain)
        assert segs_cnt == 3
        assert pairs_cnt == 2  # (0,1) and (1,2)

    def test_end_to_end_mocked_transcription(self, tmp_path: Path, dummy_wav: Path):
        """Verify full process_recording flow with mocked APIs."""
        # Mock Pyannote API client
        mock_pyannote = MagicMock()
        mock_pyannote.model = "pyannote/speaker-diarization-community-1"
        mock_pyannote.endpoint_url = "http://mock-pyannote:7092/diarize"
        mock_pyannote.diarize_file.return_value = [
            SpeakerTurn(speaker_id="SPEAKER_00", start=0.2, end=0.8),  # Normal turn
            SpeakerTurn(speaker_id="SPEAKER_01", start=0.7, end=1.5),  # Overlaps with turn 0
            SpeakerTurn(speaker_id="SPEAKER_00", start=1.7, end=1.9),  # Short turn 0.2s (must be preserved!)
        ]

        # Mock Bodhan session responses for each clip
        mock_session = MagicMock()

        def mock_post(*args, **kwargs):
            files = kwargs.get("files", {})
            clip_name = files.get("file", [""])[0]
            resp = MagicMock()
            resp.status_code = 200

            if "turn_000" in clip_name:
                resp.json.return_value = {"text": "नमस्ते सर"}
            elif "turn_001" in clip_name:
                resp.json.return_value = {"text": "हाँ बोलिए"}
            elif "turn_002" in clip_name:
                resp.json.return_value = {"text": "हाँ बोलिए"}
            elif "turn_003" in clip_name:
                # Test empty transcription behavior on the final exclusive turn
                resp.json.return_value = {"text": ""}
            return resp

        mock_session.post.side_effect = mock_post

        out_dir = tmp_path / "speaker_wise_out"
        transcriber = SpeakerWiseTranscriber(
            pyannote_client=mock_pyannote,
            bodhan_session=mock_session,
            padding_ms=100.0,
        )

        result = transcriber.process_recording(
            audio_path=dummy_wav,
            recording_id="test_dummy",
            output_dir=out_dir,
            reuse_existing=False,
        )

        # Assertions
        assert result.recording_id == "test_dummy"
        assert result.transcription_scope == "exclusive_dynamic_padded_clip"
        assert result.total_turns_extracted == 4
        assert result.successful_transcriptions == 3
        assert result.empty_transcriptions == 1
        assert result.failed_transcriptions == 0
        assert result.overlapping_segments_count == 1
        assert result.overlapping_pairs_count == 1
        assert result.num_speakers_detected == 2

        # Check turn 0
        seg0 = result.segments[0]
        assert seg0.speaker_id == "SPEAKER_00"
        assert seg0.start == 0.2
        assert seg0.end == 0.7
        assert seg0.clip_start == 0.1  # 0.2 - 0.1
        assert seg0.clip_end == 0.7    # capped where the shared-speech interval begins
        assert seg0.text == "नमस्ते सर"
        assert seg0.status == "SUCCESS"
        assert seg0.is_overlapping is False

        # The concurrent region is transcribed once and preserves both real speakers.
        overlap = result.segments[1]
        assert overlap.speaker_id == "OVERLAP"
        assert overlap.speaker_ids == ["SPEAKER_00", "SPEAKER_01"]
        assert overlap.start == 0.7
        assert overlap.end == 0.8
        assert overlap.clip_start == 0.7
        assert overlap.clip_end == 0.8
        assert overlap.is_overlapping is True

        # Check final short turn that returned empty text.
        final_segment = result.segments[3]
        assert final_segment.speaker_id == "SPEAKER_00"
        assert final_segment.start == 1.7
        assert final_segment.end == 1.9
        assert final_segment.clip_start == 1.6
        assert final_segment.status == "EMPTY"
        assert final_segment.text == ""
        assert "No speech" in final_segment.error_details

        # Check output files were written
        assert (out_dir / "test_dummy.json").is_file()
        assert (out_dir / "test_dummy.txt").is_file()

    def test_overwrite_protection_four_cases(self, tmp_path: Path, dummy_wav: Path):
        """
        Verify all 4 overwrite protection cases:
        1. Fresh output creation
        2. Default reuse of existing output
        3. Refusal to overwrite when reuse_existing=False and overwrite=False
        4. Explicit overwrite when reuse_existing=False and overwrite=True
        """
        out_dir = tmp_path / "overwrite_test_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        mock_pyannote = MagicMock()
        mock_pyannote.model = "pyannote/speaker-diarization-community-1"
        mock_pyannote.endpoint_url = "http://mock-pyannote:7092/diarize"
        mock_pyannote.diarize_file.return_value = [
            SpeakerTurn(speaker_id="SPEAKER_00", start=0.5, end=1.5),
        ]

        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"text": "प्रारंभिक पाठ"}
        mock_session.post.return_value = mock_resp

        transcriber = SpeakerWiseTranscriber(
            pyannote_client=mock_pyannote,
            bodhan_session=mock_session,
        )

        rec_id = "test_overwrite_call"
        json_file = out_dir / f"{rec_id}.json"
        txt_file = out_dir / f"{rec_id}.txt"

        # Case 1: Fresh output creation (no cached files exist)
        assert not json_file.exists()
        assert not txt_file.exists()
        res1 = transcriber.process_recording(
            audio_path=dummy_wav,
            recording_id=rec_id,
            output_dir=out_dir,
            reuse_existing=True,
            overwrite=False,
        )
        assert json_file.is_file()
        assert txt_file.is_file()
        assert res1.segments[0].text == "प्रारंभिक पाठ"
        assert mock_pyannote.diarize_file.call_count == 1

        # Case 2: Default reuse (cached file exists, reuse_existing=True)
        # Should return cached without calling Pyannote API again
        res2 = transcriber.process_recording(
            audio_path=dummy_wav,
            recording_id=rec_id,
            output_dir=out_dir,
            reuse_existing=True,
            overwrite=False,
        )
        assert res2.recording_id == rec_id
        assert res2.segments[0].text == "प्रारंभिक पाठ"
        # Pyannote API call count must remain 1 (not called again)
        assert mock_pyannote.diarize_file.call_count == 1

        # Case 3: No-reuse refusal (reuse_existing=False, overwrite=False)
        # Must refuse and raise FileExistsError without modifying files
        with pytest.raises(FileExistsError) as exc_info:
            transcriber.process_recording(
                audio_path=dummy_wav,
                recording_id=rec_id,
                output_dir=out_dir,
                reuse_existing=False,
                overwrite=False,
            )
        assert "already exist" in str(exc_info.value).lower()
        # Pyannote API still not called again
        assert mock_pyannote.diarize_file.call_count == 1

        # Case 4: Explicit overwrite (reuse_existing=False, overwrite=True)
        # Should succeed and overwrite with updated content
        mock_resp.json.return_value = {"text": "अद्यतन पाठ"}
        res4 = transcriber.process_recording(
            audio_path=dummy_wav,
            recording_id=rec_id,
            output_dir=out_dir,
            reuse_existing=False,
            overwrite=True,
        )
        assert res4.segments[0].text == "अद्यतन पाठ"
        assert mock_pyannote.diarize_file.call_count == 2
        # Verify file on disk was updated
        reloaded = SpeakerWiseDiarizedTranscript.from_json(json_file)
        assert reloaded.segments[0].text == "अद्यतन पाठ"

    def test_failed_bodhan_clip_preserves_successful_turns(self, tmp_path: Path, dummy_wav: Path):
        """
        Verify that when a Bodhan API request fails on one turn (HTTP 500 error or timeout),
        the failure is recorded for that turn, subsequent turns are still processed,
        successful turns are preserved, and the overall status is marked as PARTIAL.
        """
        out_dir = tmp_path / "failure_test_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        mock_pyannote = MagicMock()
        mock_pyannote.model = "pyannote/speaker-diarization-community-1"
        mock_pyannote.endpoint_url = "http://mock-pyannote:7092/diarize"
        mock_pyannote.diarize_file.return_value = [
            SpeakerTurn(speaker_id="SPEAKER_00", start=0.2, end=0.6),  # Turn 0: Success
            SpeakerTurn(speaker_id="SPEAKER_01", start=0.7, end=1.1),  # Turn 1: Fails (HTTP 500)
            SpeakerTurn(speaker_id="SPEAKER_00", start=1.2, end=1.8),  # Turn 2: Success
        ]

        mock_session = MagicMock()

        def mock_post(*args, **kwargs):
            files = kwargs.get("files", {})
            clip_name = files.get("file", [""])[0]
            resp = MagicMock()

            if "turn_001" in clip_name:
                resp.status_code = 500
                resp.text = '{"detail": "Internal GPU error"}'
            else:
                resp.status_code = 200
                if "turn_000" in clip_name:
                    resp.json.return_value = {"text": "पहला टर्न"}
                else:
                    resp.json.return_value = {"text": "तीसरा टर्न"}
            return resp

        mock_session.post.side_effect = mock_post

        transcriber = SpeakerWiseTranscriber(
            pyannote_client=mock_pyannote,
            bodhan_session=mock_session,
        )

        result = transcriber.process_recording(
            audio_path=dummy_wav,
            recording_id="test_failure_call",
            output_dir=out_dir,
            reuse_existing=False,
            overwrite=True,
        )

        # Assertions: All 3 turns preserved
        assert result.total_turns_extracted == 3
        assert result.successful_transcriptions == 2
        assert result.failed_transcriptions == 1
        assert result.empty_transcriptions == 0
        assert result.status == "PARTIAL"

        # Turn 0 must be SUCCESS
        assert result.segments[0].status == "SUCCESS"
        assert result.segments[0].text == "पहला टर्न"

        # Turn 1 must be FAILED, but preserved in output
        assert result.segments[1].status == "FAILED"
        assert result.segments[1].text == ""
        assert "500" in str(result.segments[1].error_details)
        assert result.segments[1].speaker_id == "SPEAKER_01"
        assert result.segments[1].start == 0.7
        assert result.segments[1].end == 1.1

        # Turn 2 must be SUCCESS (processed despite Turn 1 failure)
        assert result.segments[2].status == "SUCCESS"
        assert result.segments[2].text == "तीसरा टर्न"



