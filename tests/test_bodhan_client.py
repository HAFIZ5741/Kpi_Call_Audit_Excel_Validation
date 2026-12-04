"""
Unit Tests for Bodhan AI (Indic-Transcribe-Flex NeMo) API Client and Integration.

Covers:
1. Bodhan AI health check endpoint
2. Successful transcription parsing and canonical Transcript model creation
3. Pretty-printed JSON (indent=2) and companion TXT output generation
4. Timeout and connection error handling
5. HTTP 422 and invalid JSON handling
6. Caching and duplicate processing prevention (reuse_existing=True/False)
7. AudioTranscriber routing to provider='bodhan_ai'
8. WhisperAPIClient automatic fallback to Bodhan /transcribe upon HTTP 404
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from app.core.config import Settings
from app.transcription.bodhan_client import BodhanAIClient, BodhanAIError
from app.transcription.transcriber import AudioTranscriber, TranscriptionError
from app.transcription.whisper_api_client import WhisperAPIClient


@pytest.fixture
def mock_settings(tmp_path: Path) -> Settings:
    """Fixture providing isolated Settings with temporary directories."""
    settings = Settings()
    settings.BASE_DIR = tmp_path
    settings.BODHAN_API_BASE_URL = "http://mock-bodhan-api:7091"
    settings.WHISPER_API_BASE_URL = "http://mock-bodhan-api:7091"
    settings.ensure_directories()
    return settings


@pytest.fixture
def sample_wav(tmp_path: Path) -> Path:
    """Fixture creating a dummy WAV file for testing."""
    wav_path = tmp_path / "MOCK_CALL_002.wav"
    wav_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00")
    return wav_path


@pytest.fixture
def mock_bodhan_response() -> dict:
    """Sample response matching the VM's Indic-Transcribe-Flex NeMo API output."""
    return {
        "recording_id": "MOCK_CALL_002",
        "source_file": "MOCK_CALL_002.wav",
        "language": "hi",
        "language_probability": 1.0,
        "duration": 24.5,
        "model": "bodhan-ai/indic-transcribe-flex:nemo",
        "processing_time_seconds": 1.25,
        "segments": [
            {
                "segment_id": 0,
                "start": 0.0,
                "end": 12.0,
                "text": "नमस्ते मोनिका मैम सौरभ बोल रहा हूँ",
                "words": None,
                "speaker": None,
            },
            {
                "segment_id": 1,
                "start": 12.0,
                "end": 24.5,
                "text": "एच डी एफ सी सिक्योरिटी से सर्विस कॉल किया था",
                "words": None,
                "speaker": None,
            },
        ],
        "provider": "nemo",
        "transcription_mode": "segmented",
        "api_cost_inr": None,
        "provider_metadata": {
            "backend": "nemo",
            "batch_size": 8,
            "sample_rate": 16000,
        },
        "status": "SUCCESS",
        "text": "नमस्ते मोनिका मैम सौरभ बोल रहा हूँ एच डी एफ सी सिक्योरिटी से सर्विस कॉल किया था",
        "raw_api_response": {
            "segment_count": 2,
            "timestamps": "pause-based chunk boundaries",
        },
    }


class TestBodhanAIClient:
    def test_bodhan_health_check(self, mock_settings: Settings):
        """1. Verify health check succeeds when server is ready."""
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "ready", "backend": "nemo", "gpu": "NVIDIA GB10"}
        mock_session.get.return_value = mock_resp

        client = BodhanAIClient(settings=mock_settings, session=mock_session)
        health = client.check_health()
        assert health["status"] == "ready"
        assert health["backend"] == "nemo"

    def test_bodhan_api_success_json_parsing(
        self, mock_settings: Settings, sample_wav: Path, mock_bodhan_response: dict
    ):
        """2. Verify successful Bodhan AI response parsing into canonical Transcript."""
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_bodhan_response
        mock_session.post.return_value = mock_resp

        client = BodhanAIClient(settings=mock_settings, session=mock_session)
        transcript = client.transcribe_file(sample_wav, reuse_existing=False)

        assert transcript.recording_id == "MOCK_CALL_002"
        assert transcript.language == "hi"
        assert transcript.duration == 24.5
        assert transcript.provider == "bodhan_ai"
        assert len(transcript.segments) == 2
        assert transcript.segments[0].text == "नमस्ते मोनिका मैम सौरभ बोल रहा हूँ"
        assert transcript.segments[1].start == 12.0
        assert transcript.segments[1].end == 24.5

    def test_bodhan_output_formatting(
        self, mock_settings: Settings, sample_wav: Path, mock_bodhan_response: dict
    ):
        """3. Verify saved JSON is multiline (indent=2) and companion TXT is properly formatted."""
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_bodhan_response
        mock_session.post.return_value = mock_resp

        client = BodhanAIClient(settings=mock_settings, session=mock_session)
        client.transcribe_file(sample_wav, reuse_existing=False)

        json_path = mock_settings.bodhan_transcripts_dir / "MOCK_CALL_002.json"
        txt_path = mock_settings.bodhan_transcripts_dir / "MOCK_CALL_002.txt"

        assert json_path.is_file()
        assert txt_path.is_file()

        # Verify JSON is multiline (not a single minified line)
        json_content = json_path.read_text(encoding="utf-8")
        lines = json_content.splitlines()
        assert len(lines) > 20, "JSON should be formatted across multiple lines with indentation"
        assert '  "recording_id": "MOCK_CALL_002",' in lines

        # Verify TXT has human-readable timestamp markers
        txt_content = txt_path.read_text(encoding="utf-8")
        assert "[00:00.00 -> 00:12.00] नमस्ते मोनिका मैम सौरभ बोल रहा हूँ" in txt_content
        assert "[00:12.00 -> 00:24.50] एच डी एफ सी सिक्योरिटी से सर्विस कॉल किया था" in txt_content

    def test_bodhan_api_timeout(self, mock_settings: Settings, sample_wav: Path):
        """4. Verify timeout raises BodhanAIError."""
        mock_session = MagicMock()
        mock_session.post.side_effect = requests.exceptions.Timeout("Read timed out after 600s")

        client = BodhanAIClient(settings=mock_settings, session=mock_session)
        with pytest.raises(BodhanAIError, match="timed out"):
            client.transcribe_file(sample_wav, reuse_existing=False)

    def test_bodhan_api_connection_error(self, mock_settings: Settings, sample_wav: Path):
        """5. Verify connection error raises BodhanAIError."""
        mock_session = MagicMock()
        mock_session.post.side_effect = requests.exceptions.ConnectionError("Connection refused")

        client = BodhanAIClient(settings=mock_settings, session=mock_session)
        with pytest.raises(BodhanAIError, match="Failed to connect"):
            client.transcribe_file(sample_wav, reuse_existing=False)

    def test_bodhan_api_http_error(self, mock_settings: Settings, sample_wav: Path):
        """6. Verify HTTP non-200 raises BodhanAIError."""
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 422
        mock_resp.text = '{"detail": "Validation error"}'
        mock_session.post.return_value = mock_resp

        client = BodhanAIClient(settings=mock_settings, session=mock_session)
        with pytest.raises(BodhanAIError, match="HTTP 422"):
            client.transcribe_file(sample_wav, reuse_existing=False)

    def test_bodhan_caching_and_reuse(
        self, mock_settings: Settings, sample_wav: Path, mock_bodhan_response: dict
    ):
        """7. Verify reuse_existing=True skips API call when valid transcript exists."""
        out_dir = mock_settings.bodhan_transcripts_dir
        cached_json = out_dir / "MOCK_CALL_002.json"
        cached_payload = {
            "recording_id": "MOCK_CALL_002",
            "source_file": "MOCK_CALL_002.wav",
            "provider": "bodhan_ai",
            "model": "bodhan-ai/indic-transcribe-flex:nemo",
            "duration": 24.5,
            "processing_time_seconds": 1.0,
            "text": "Cached Bodhan transcript",
            "segments": [{"segment_id": 0, "start": 0.0, "end": 24.5, "text": "Cached Bodhan transcript"}],
        }
        cached_json.write_text(json.dumps(cached_payload, indent=2), encoding="utf-8")

        mock_session = MagicMock()
        client = BodhanAIClient(settings=mock_settings, session=mock_session)

        # Reusing existing: no network call
        transcript = client.transcribe_file(sample_wav, reuse_existing=True)
        assert transcript.full_text == "Cached Bodhan transcript"
        mock_session.post.assert_not_called()

        # Explicit reprocessing: calls network
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_bodhan_response
        mock_session.post.return_value = mock_resp

        fresh = client.transcribe_file(sample_wav, reuse_existing=False)
        assert "नमस्ते मोनिका" in fresh.full_text
        assert mock_session.post.call_count == 1


class TestBodhanIntegration:
    def test_audio_transcriber_with_bodhan(
        self, mock_settings: Settings, sample_wav: Path, mock_bodhan_response: dict
    ):
        """8. Verify AudioTranscriber(provider='bodhan_ai') uses BodhanAIClient."""
        with patch("app.transcription.bodhan_client.requests.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = mock_bodhan_response
            mock_session.post.return_value = mock_resp
            mock_session_cls.return_value = mock_session

            transcriber = AudioTranscriber(provider="bodhan_ai", settings=mock_settings)
            transcript = transcriber.transcribe_file(sample_wav, reuse_existing=False)

            assert transcript.recording_id == "MOCK_CALL_002"
            assert transcript.provider == "bodhan_ai"
            assert len(transcript.segments) == 2

    def test_whisper_api_client_fallback_to_bodhan_on_404(
        self, mock_settings: Settings, sample_wav: Path, mock_bodhan_response: dict
    ):
        """9. Verify WhisperAPIClient recovers from 404 by falling back to Bodhan /transcribe."""
        mock_session = MagicMock()
        # First call to /v1/audio/transcriptions returns 404
        whisper_404_resp = MagicMock()
        whisper_404_resp.status_code = 404
        whisper_404_resp.text = "Not Found"

        # Second call to /transcribe returns 200 with Bodhan payload
        bodhan_200_resp = MagicMock()
        bodhan_200_resp.status_code = 200
        bodhan_200_resp.json.return_value = mock_bodhan_response

        mock_session.post.side_effect = [whisper_404_resp, bodhan_200_resp]

        client = WhisperAPIClient(settings=mock_settings, session=mock_session)
        transcript = client.transcribe_file(sample_wav, reuse_existing=False)

        assert transcript.recording_id == "MOCK_CALL_002"
        assert len(transcript.segments) == 2
        assert mock_session.post.call_count == 2
