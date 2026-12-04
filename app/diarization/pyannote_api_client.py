"""
Pyannote Remote Diarization API Client.

Connects to the remote Pyannote Diarization API endpoint on the GPU VM
(e.g. POST http://122.170.2.205:7092/diarize) to perform speaker diarization
using pyannote/speaker-diarization-community-1 on CUDA.

Features:
- Health check (/health)
- Optional num_speakers parameter (or None for automatic speaker count detection)
- Retries ONLY for transient errors (connection errors, timeouts, HTTP 429, 5xx)
- Never retries client validation errors (HTTP 400, 422, etc.)
- Normalizes speaker IDs to canonical format (SPEAKER_00, SPEAKER_01)
- Extracts SpeakerTurn objects sorted chronologically by start timestamp
"""

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.core.config import Settings, get_settings

logger = logging.getLogger("call_audit.diarization.pyannote_api")


class PyannoteAPIError(Exception):
    """Raised when remote Pyannote diarization API fails."""
    pass


@dataclass
class SpeakerTurn:
    """A single speaker speech turn interval."""
    speaker_id: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)


def _normalize_speaker_id(raw_speaker: str) -> str:
    """Normalize raw speaker label (e.g. 'SPEAKER_00', 'spk_0') to canonical SPEAKER_00 format."""
    raw = str(raw_speaker).strip()
    if raw.upper().startswith("SPEAKER_"):
        suffix = raw[8:]
        try:
            num = int(suffix)
            return f"SPEAKER_{num:02d}"
        except ValueError:
            return raw.upper()

    digits = "".join(ch for ch in raw if ch.isdigit())
    if digits:
        try:
            num = int(digits)
            return f"SPEAKER_{num:02d}"
        except ValueError:
            pass

    return f"SPEAKER_{raw.upper()}"


class PyannoteAPIClient:
    """
    Client for remote Pyannote Speaker Diarization service on GPU VM.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
        settings: Optional[Settings] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        """
        Initialize the Pyannote API Client.

        Args:
            base_url: Remote API base URL (e.g. http://122.170.2.205:7092).
            timeout: Request timeout in seconds.
            settings: Application settings instance.
            session: Optional pre-configured requests.Session (for DI / mocking).
        """
        self.settings = settings or get_settings()
        raw_url = base_url or getattr(self.settings, "PYANNOTE_API_BASE_URL", "http://122.170.2.205:7092")
        self.base_url = str(raw_url).rstrip("/")
        self.timeout = int(timeout or getattr(self.settings, "PYANNOTE_API_TIMEOUT", 300))
        self.model = "pyannote/speaker-diarization-community-1"

        if session is not None:
            self.session = session
        else:
            self.session = requests.Session()
            # Retry ONLY transient errors: 429, 500, 502, 503, 504.
            # Never retry 400, 422, 404, etc.
            retry_strategy = Retry(
                total=3,
                backoff_factor=1.0,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=["GET", "POST"],
                raise_on_status=False,
            )
            adapter = HTTPAdapter(max_retries=retry_strategy)
            self.session.mount("http://", adapter)
            self.session.mount("https://", adapter)

    @property
    def endpoint_url(self) -> str:
        """Full diarization endpoint URL."""
        return f"{self.base_url}/diarize"

    @property
    def health_url(self) -> str:
        """Health check endpoint URL."""
        return f"{self.base_url}/health"

    def check_health(self) -> Dict[str, Any]:
        """Verify remote server connectivity and GPU status."""
        try:
            resp = self.session.get(self.health_url, timeout=5)
            if resp.status_code == 200:
                return resp.json()
            return {"status": "unhealthy", "code": resp.status_code}
        except Exception as exc:
            return {"status": "unreachable", "error": str(exc)}

    def diarize_file(
        self,
        audio_path: Union[str, Path],
        num_speakers: Optional[int] = None,
    ) -> List[SpeakerTurn]:
        """
        Diarize an audio file via the remote Pyannote API.

        Args:
            audio_path: Path to the input audio file (.wav).
            num_speakers: Optional explicit speaker count. If None, Pyannote automatically detects speakers.

        Returns:
            List of SpeakerTurn objects sorted chronologically by start timestamp.

        Raises:
            FileNotFoundError: If audio file does not exist.
            PyannoteAPIError: If API call fails or response cannot be parsed.
        """
        audio_path = Path(audio_path).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        params = {}
        if num_speakers is not None and num_speakers > 0:
            params["num_speakers"] = int(num_speakers)

        logger.info(
            "Sending %s (%.1f KB) to Pyannote API at %s (num_speakers=%s)",
            audio_path.name,
            audio_path.stat().st_size / 1024,
            self.endpoint_url,
            num_speakers,
        )

        try:
            with open(audio_path, "rb") as f:
                files = {"file": (audio_path.name, f, "audio/wav")}
                response = self.session.post(
                    self.endpoint_url,
                    params=params,
                    files=files,
                    headers={"accept": "application/json"},
                    timeout=self.timeout,
                )
        except requests.exceptions.Timeout as e:
            msg = f"Pyannote API request timed out after {self.timeout}s for {audio_path.name}: {e}"
            logger.error(msg)
            raise PyannoteAPIError(msg) from e
        except requests.exceptions.ConnectionError as e:
            msg = f"Failed to connect to Pyannote API at {self.endpoint_url} for {audio_path.name}: {e}"
            logger.error(msg)
            raise PyannoteAPIError(msg) from e
        except Exception as e:
            msg = f"Unexpected network failure calling Pyannote API for {audio_path.name}: {e}"
            logger.error(msg)
            raise PyannoteAPIError(msg) from e

        # Handle non-transient client errors without retry
        if response.status_code == 422:
            msg = f"Pyannote API validation error (422) for {audio_path.name}: {response.text}"
            logger.error(msg)
            raise PyannoteAPIError(msg)

        if response.status_code != 200:
            msg = f"Pyannote API returned error status {response.status_code} for {audio_path.name}: {response.text}"
            logger.error(msg)
            raise PyannoteAPIError(msg)

        try:
            data = response.json()
        except Exception as e:
            msg = f"Failed to parse JSON response from Pyannote API: {response.text[:200]}"
            logger.error(msg)
            raise PyannoteAPIError(msg) from e

        raw_segments = data.get("segments", [])
        turns: List[SpeakerTurn] = []
        for seg in raw_segments:
            raw_speaker = seg.get("speaker", "SPEAKER_00")
            spk_id = _normalize_speaker_id(raw_speaker)
            st = round(float(seg.get("start", 0.0)), 3)
            en = round(float(seg.get("end", 0.0)), 3)
            if en >= st:
                turns.append(SpeakerTurn(speaker_id=spk_id, start=st, end=en))

        # Sort chronologically by start timestamp (break ties with end)
        turns.sort(key=lambda t: (t.start, t.end))
        logger.info(
            "Pyannote API detected %d speaker turns across %s for %s",
            len(turns),
            set(t.speaker_id for t in turns),
            audio_path.name,
        )
        return turns

