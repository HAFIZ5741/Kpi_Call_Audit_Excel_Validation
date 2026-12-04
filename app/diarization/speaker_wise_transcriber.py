"""
Speaker-Wise Diarized Transcriber Module.

Orchestrates the end-to-end speaker-wise transcription pipeline:
1. Validates input audio: 16kHz, mono, PCM 16-bit WAV.
2. Diarizes full audio using remote Pyannote Community-1 API (Port 7092).
3. Consolidates fragmented turns and builds a non-overlapping transcription timeline.
4. Extracts each timeline interval once with non-sharing dynamic boundary padding.
5. Transcribes each clip sequentially via remote Bodhan AI API (Port 7091).
6. Preserves true speech timestamps separately from padded clip boundaries.
7. Assembles SpeakerWiseDiarizedTranscript with overlap counts and speaker statistics.
8. Safely manages and cleans up temporary audio slices.
"""

import io
import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import requests
import soundfile as sf
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.core.config import Settings, get_settings
from app.diarization.pyannote_api_client import PyannoteAPIClient, PyannoteAPIError, SpeakerTurn
from app.diarization.speaker_wise_schema import (
    SpeakerStats,
    SpeakerWiseDiarizedTranscript,
    SpeakerWiseSegment,
)

logger = logging.getLogger("call_audit.diarization.speaker_wise")


@dataclass(frozen=True)
class TranscriptionTurn:
    """A non-overlapping interval sent to STT exactly once."""

    speaker_ids: Tuple[str, ...]
    start: float
    end: float

    @property
    def speaker_id(self) -> str:
        return self.speaker_ids[0] if len(self.speaker_ids) == 1 else "OVERLAP"

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)


class SpeakerWiseTranscriptionError(Exception):
    """Raised when speaker-wise transcription pipeline fails."""
    pass


def save_pure_diarization(
    speaker_turns: List[SpeakerTurn],
    recording_id: str,
    source_file: str,
    total_duration: float,
    diarization_model: str = "pyannote/speaker-diarization-community-1",
    diarization_endpoint: str = "http://122.170.2.205:7092/diarize",
    diarization_time_seconds: Optional[float] = None,
    num_speakers_requested: Optional[int] = None,
    output_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """
    Save pure speaker diarization JSON and companion TXT (without STT transcription text).

    Args:
        speaker_turns: Chronological speaker turn intervals.
        recording_id: Unique recording identifier.
        source_file: Name of the source audio file.
        total_duration: Total audio duration in seconds.
        diarization_model: Pyannote model identifier.
        diarization_endpoint: Remote API endpoint URL.
        diarization_time_seconds: Processing latency in seconds.
        num_speakers_requested: Explicit speaker count requested if any.
        output_dir: Destination directory. Defaults to settings.speaker_diarization_dir.

    Returns:
        Tuple of (json_path, txt_path).
    """
    settings = get_settings()
    out_dir = output_dir or getattr(
        settings,
        "speaker_diarization_dir",
        settings.diarized_transcripts_dir / "speaker_diarization",
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_speakers = sorted(list(set(t.speaker_id for t in speaker_turns)))
    segments_payload = [
        {
            "segment_id": idx,
            "speaker_id": turn.speaker_id,
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "duration": round(turn.end - turn.start, 3),
        }
        for idx, turn in enumerate(speaker_turns)
    ]

    payload = {
        "recording_id": recording_id,
        "source_file": source_file,
        "duration": round(total_duration, 3),
        "num_speakers_detected": len(unique_speakers),
        "num_speakers_requested": num_speakers_requested,
        "diarization_provider": "pyannote_community_1_api",
        "diarization_model": diarization_model,
        "diarization_endpoint": diarization_endpoint,
        "diarization_time_seconds": diarization_time_seconds,
        "total_segments": len(segments_payload),
        "segments": segments_payload,
    }

    json_path = out_dir / f"{recording_id}.json"
    txt_path = out_dir / f"{recording_id}.txt"

    tmp_json = out_dir / f"{recording_id}.json.tmp"
    tmp_txt = out_dir / f"{recording_id}.txt.tmp"

    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    txt_lines = [
        f"RECORDING: {recording_id}",
        f"SOURCE FILE: {source_file}",
        f"DURATION: {total_duration:.2f}s",
        f"SPEAKERS DETECTED: {len(unique_speakers)}",
        f"DIARIZATION MODEL: {diarization_model}",
        "=" * 60,
        "",
    ]
    for seg in segments_payload:
        st = seg["start"]
        en = seg["end"]
        start_m, start_s = int(st // 60), st % 60
        end_m, end_s = int(en // 60), en % 60
        txt_lines.append(f"[{start_m:02d}:{start_s:05.2f} -> {end_m:02d}:{end_s:05.2f}] {seg['speaker_id']} ({seg['duration']:.2f}s)")

    with open(tmp_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_lines))

    tmp_json.replace(json_path)
    tmp_txt.replace(txt_path)
    logger.info("Saved pure speaker diarization to %s and .txt", json_path)
    return json_path, txt_path


class SpeakerWiseTranscriber:
    """
    Orchestrator for speaker-wise diarized transcription using Pyannote API + Bodhan AI API.
    """

    def __init__(
        self,
        pyannote_client: Optional[PyannoteAPIClient] = None,
        bodhan_session: Optional[requests.Session] = None,
        settings: Optional[Settings] = None,
        bodhan_base_url: Optional[str] = None,
        padding_ms: Optional[float] = None,
        merge_gap_ms: Optional[float] = None,
        bodhan_lang: Optional[str] = None,
        bodhan_timeout: int = 30,
    ) -> None:
        """
        Initialize the SpeakerWiseTranscriber.

        Args:
            pyannote_client: Pre-configured PyannoteAPIClient (for DI / testing).
            bodhan_session: Pre-configured requests.Session for Bodhan calls (for DI / testing).
            settings: Application settings instance.
            bodhan_base_url: Bodhan API base URL override (default: settings.BODHAN_API_BASE_URL).
            padding_ms: Maximum boundary padding in milliseconds (default: 200.0).
            merge_gap_ms: Maximum gap for merging nearby turns from the same speaker (default: 300.0).
            bodhan_lang: Transcription language code (default: 'hi').
            bodhan_timeout: Per-clip Bodhan API request timeout in seconds (default: 30).
        """
        self.settings = settings or get_settings()
        self.pyannote_client = pyannote_client or PyannoteAPIClient(settings=self.settings)

        raw_bodhan_url = (
            bodhan_base_url
            or getattr(self.settings, "BODHAN_API_BASE_URL", "http://122.170.2.205:7091")
        )
        self.bodhan_base_url = str(raw_bodhan_url).rstrip("/")
        self.bodhan_transcribe_url = f"{self.bodhan_base_url}/transcribe"
        self.bodhan_lang = bodhan_lang or getattr(self.settings, "BODHAN_LANG", "hi")
        self.bodhan_timeout = bodhan_timeout

        self.padding_ms = float(
            padding_ms
            if padding_ms is not None
            else getattr(self.settings, "SPEAKER_WISE_PADDING_MS", 200.0)
        )
        self.merge_gap_ms = float(
            merge_gap_ms
            if merge_gap_ms is not None
            else getattr(self.settings, "SPEAKER_WISE_MERGE_GAP_MS", 300.0)
        )
        if bodhan_session is not None:
            self.bodhan_session = bodhan_session
        else:
            self.bodhan_session = requests.Session()
            # Retry ONLY transient errors (connection failures, timeouts, HTTP 429, 5xx).
            # Do NOT retry client errors (400, 422, etc.).
            retry_strategy = Retry(
                total=3,
                backoff_factor=1.0,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=["POST"],
                raise_on_status=False,
            )
            adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=10)
            self.bodhan_session.mount("http://", adapter)
            self.bodhan_session.mount("https://", adapter)

    def validate_audio(self, audio_path: Path) -> Tuple[int, int, float]:
        """
        Validate audio file specifications before processing.

        Checks:
        - File exists and is valid WAV format.
        - Sample rate is exactly 16,000 Hz.
        - Channel count is exactly 1 (Mono).
        - Duration is > 0 seconds.

        Returns:
            Tuple of (sample_rate, total_samples, total_duration_seconds).

        Raises:
            SpeakerWiseTranscriptionError: If audio does not meet criteria.
        """
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            info = sf.info(str(audio_path))
        except Exception as exc:
            raise SpeakerWiseTranscriptionError(f"Cannot read audio metadata for {audio_path.name}: {exc}") from exc

        if info.format.upper() != "WAV":
            raise SpeakerWiseTranscriptionError(f"Audio format must be WAV, got: {info.format} for {audio_path.name}")

        if info.samplerate != 16000:
            raise SpeakerWiseTranscriptionError(
                f"Audio sample rate must be 16,000 Hz, got: {info.samplerate} Hz for {audio_path.name}. "
                f"Preprocess with 16kHz standardizer first."
            )

        if info.channels != 1:
            raise SpeakerWiseTranscriptionError(
                f"Audio must be mono (1 channel), got: {info.channels} channels for {audio_path.name}."
            )

        duration = round(info.frames / float(info.samplerate), 3)
        if duration <= 0:
            raise SpeakerWiseTranscriptionError(f"Audio duration must be > 0s, got: {duration}s for {audio_path.name}")

        return info.samplerate, info.frames, duration

    def _detect_overlaps(self, turns: List[SpeakerTurn]) -> Tuple[List[Dict[str, Any]], int, int]:
        """
        Analyze speaker turns and detect all overlapping speech intervals.

        Returns:
            Tuple of:
            - List of per-segment overlap metadata dicts
            - Total count of overlapping segments
            - Total count of distinct overlapping segment pairs (i, j) where i < j
        """
        n = len(turns)
        overlap_meta: List[Dict[str, Any]] = [
            {"is_overlapping": False, "overlap_with": [], "overlap_duration": 0.0}
            for _ in range(n)
        ]
        pairs_count = 0

        for i in range(n):
            for j in range(i + 1, n):
                t1 = turns[i]
                t2 = turns[j]

                # Check temporal intersection
                overlap_start = max(t1.start, t2.start)
                overlap_end = min(t1.end, t2.end)

                if overlap_end > overlap_start:
                    dur = round(overlap_end - overlap_start, 3)
                    pairs_count += 1

                    overlap_meta[i]["is_overlapping"] = True
                    overlap_meta[i]["overlap_with"].append(j)
                    overlap_meta[i]["overlap_duration"] = round(overlap_meta[i]["overlap_duration"] + dur, 3)

                    overlap_meta[j]["is_overlapping"] = True
                    overlap_meta[j]["overlap_with"].append(i)
                    overlap_meta[j]["overlap_duration"] = round(overlap_meta[j]["overlap_duration"] + dur, 3)

        overlapping_segments_count = sum(1 for m in overlap_meta if m["is_overlapping"])
        return overlap_meta, overlapping_segments_count, pairs_count

    def _merge_nearby_speaker_turns(self, turns: List[SpeakerTurn]) -> List[SpeakerTurn]:
        """Merge nearby fragments belonging to the same speaker before timeline splitting."""
        merge_gap = self.merge_gap_ms / 1000.0
        by_speaker: Dict[str, List[SpeakerTurn]] = {}
        sorted_turns = sorted(turns, key=lambda item: (item.speaker_id, item.start, item.end))
        for turn in sorted_turns:
            by_speaker.setdefault(turn.speaker_id, []).append(turn)

        merged: List[SpeakerTurn] = []
        for speaker_id, speaker_turns in by_speaker.items():
            current = speaker_turns[0]
            for turn in speaker_turns[1:]:
                gap_contains_other_speaker = (
                    turn.start > current.end
                    and any(
                        other.speaker_id != speaker_id
                        and other.start < turn.start
                        and other.end > current.end
                        for other in sorted_turns
                    )
                )
                if turn.start <= current.end or (
                    turn.start <= current.end + merge_gap and not gap_contains_other_speaker
                ):
                    current = SpeakerTurn(
                        speaker_id=speaker_id,
                        start=current.start,
                        end=max(current.end, turn.end),
                    )
                else:
                    merged.append(current)
                    current = turn
            merged.append(current)

        return sorted(merged, key=lambda item: (item.start, item.end, item.speaker_id))

    def _build_exclusive_transcription_turns(self, turns: List[SpeakerTurn]) -> List[TranscriptionTurn]:
        """Convert diarization turns into one non-overlapping STT interval per timeline region."""
        if not turns:
            return []

        cleaned_turns = self._merge_nearby_speaker_turns(turns)
        boundaries = sorted({point for turn in cleaned_turns for point in (turn.start, turn.end)})
        exclusive: List[TranscriptionTurn] = []

        for start, end in zip(boundaries, boundaries[1:]):
            if end <= start:
                continue
            active_speakers = tuple(sorted({
                turn.speaker_id
                for turn in cleaned_turns
                if turn.start < end and turn.end > start
            }))
            if not active_speakers:
                continue

            if exclusive and exclusive[-1].speaker_ids == active_speakers:
                previous = exclusive[-1]
                exclusive[-1] = TranscriptionTurn(
                    speaker_ids=active_speakers,
                    start=previous.start,
                    end=end,
                )
            else:
                exclusive.append(TranscriptionTurn(active_speakers, start, end))

        merge_gap = self.merge_gap_ms / 1000.0
        consolidated: List[TranscriptionTurn] = []
        for turn in exclusive:
            if (
                consolidated
                and consolidated[-1].speaker_ids == turn.speaker_ids
                and turn.start - consolidated[-1].end <= merge_gap
            ):
                previous = consolidated[-1]
                consolidated[-1] = TranscriptionTurn(previous.speaker_ids, previous.start, turn.end)
            else:
                consolidated.append(turn)

        return consolidated

    @staticmethod
    def _dynamic_clip_bounds(
        turns: List[TranscriptionTurn],
        index: int,
        padding_seconds: float,
        total_duration: float,
    ) -> Tuple[float, float]:
        """Apply padding without allowing neighboring transcription clips to share audio."""
        turn = turns[index]
        clip_start = max(0.0, turn.start - padding_seconds)
        clip_end = min(total_duration, turn.end + padding_seconds)

        if index > 0:
            previous = turns[index - 1]
            clip_start = max(clip_start, (previous.end + turn.start) / 2.0)
        if index + 1 < len(turns):
            following = turns[index + 1]
            clip_end = min(clip_end, (turn.end + following.start) / 2.0)

        return round(clip_start, 6), round(clip_end, 6)

    def _transcribe_clip_bytes(
        self,
        clip_bytes: bytes,
        clip_name: str,
        lang: str,
    ) -> Tuple[str, str, Optional[str]]:
        """
        Send an extracted audio clip to Bodhan AI API sequentially.

        Returns:
            Tuple of (status, text, error_details)
            status: "SUCCESS" | "EMPTY" | "FAILED"
        """
        files = {"file": (clip_name, clip_bytes, "audio/wav")}
        data = {
            "lang": lang,
            "batch_size": "1",
            "response_format": "json",
        }

        try:
            resp = self.bodhan_session.post(
                self.bodhan_transcribe_url,
                files=files,
                data=data,
                headers={"accept": "application/json"},
                timeout=self.bodhan_timeout,
            )
        except requests.exceptions.Timeout as e:
            return "FAILED", "", f"Bodhan API timeout after {self.bodhan_timeout}s: {e}"
        except requests.exceptions.ConnectionError as e:
            return "FAILED", "", f"Bodhan API connection error: {e}"
        except Exception as e:
            return "FAILED", "", f"Bodhan API network error: {e}"

        if resp.status_code == 422:
            return "FAILED", "", f"Bodhan API 422 validation error: {resp.text}"

        if resp.status_code != 200:
            return "FAILED", "", f"Bodhan API error status {resp.status_code}: {resp.text[:300]}"

        try:
            res_json = resp.json()
        except Exception as e:
            return "FAILED", "", f"Bodhan API invalid JSON response: {resp.text[:200]}"

        text = res_json.get("text", "")
        if text is None:
            text = ""
        text = text.strip()

        if text:
            return "SUCCESS", text, None
        else:
            return "EMPTY", "", "No speech detected in audio clip"

    def process_recording(
        self,
        audio_path: Union[str, Path],
        recording_id: Optional[str] = None,
        num_speakers: Optional[int] = None,
        padding_ms: Optional[float] = None,
        lang: Optional[str] = None,
        output_dir: Optional[Path] = None,
        keep_temp_clips: bool = False,
        reuse_existing: bool = True,
        overwrite: bool = False,
    ) -> SpeakerWiseDiarizedTranscript:
        """
        Execute full speaker-wise diarized transcription for an audio recording.

        Args:
            audio_path: Path to standardized 16kHz mono WAV file.
            recording_id: Identifier for the recording (defaults to audio_path.stem).
            num_speakers: Optional explicit speaker count for Pyannote (None for auto-detection).
            padding_ms: Override boundary padding in milliseconds (defaults to self.padding_ms).
            lang: Language code for Bodhan AI (defaults to self.bodhan_lang).
            output_dir: Destination directory for output JSON and TXT.
            keep_temp_clips: If True, does not delete extracted audio slices on disk.
            reuse_existing: If True and valid output exists, reuses it without re-processing.
            overwrite: If True, allows replacing existing output JSON and TXT files.

        Returns:
            SpeakerWiseDiarizedTranscript instance.
        """
        audio_path = Path(audio_path).resolve()
        rec_id = recording_id or audio_path.stem
        target_padding_ms = float(padding_ms if padding_ms is not None else self.padding_ms)
        target_lang = lang or self.bodhan_lang

        out_dir = output_dir or self.settings.speaker_wise_bodhan_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        cached_json = out_dir / f"{rec_id}.json"
        cached_txt = out_dir / f"{rec_id}.txt"

        # Check existing cached transcript
        if reuse_existing and cached_json.is_file():
            try:
                cached = SpeakerWiseDiarizedTranscript.from_json(cached_json)
                if cached.status in ("SUCCESS", "PARTIAL") and cached.segments:
                    logger.info(
                        "Reusing cached speaker-wise transcript for %s (%d turns, %d speakers)",
                        rec_id,
                        cached.total_turns_extracted,
                        cached.num_speakers_detected,
                    )
                    return cached
            except Exception as exc:
                logger.warning("Could not read cached transcript at %s: %s. Re-running.", cached_json, exc)

        # Safety check: Refuse to overwrite existing files unless overwrite=True is explicitly set
        if not overwrite and (cached_json.is_file() or cached_txt.is_file()):
            existing_names = [p.name for p in [cached_json, cached_txt] if p.is_file()]
            raise FileExistsError(
                f"Output file(s) already exist for recording '{rec_id}' in {out_dir}: {existing_names}. "
                f"Refusing to overwrite without explicit overwrite=True."
            )

        start_time = time.perf_counter()

        # Step 1: Audio Validation
        sample_rate, total_samples, total_duration = self.validate_audio(audio_path)
        logger.info(
            "Validated audio %s: sr=%d Hz, samples=%d, duration=%.2fs",
            audio_path.name, sample_rate, total_samples, total_duration
        )

        # Step 2: Diarize via Pyannote API
        diar_start = time.perf_counter()
        speaker_turns = self.pyannote_client.diarize_file(audio_path, num_speakers=num_speakers)
        diar_time = round(time.perf_counter() - diar_start, 2)
        logger.info("Timing | Diarization elapsed %.2f s (%d turns)", diar_time, len(speaker_turns))
        print(f"\n[TIMING] Speaker Diarization elapsed: {diar_time:.2f}s ({len(speaker_turns)} turns)")

        # Save pure speaker diarization (speaker ID, start, end; without STT text)
        self._save_speaker_diarization(
            speaker_turns=speaker_turns,
            recording_id=rec_id,
            source_file=audio_path.name,
            total_duration=total_duration,
            diarization_time_seconds=diar_time,
            num_speakers_requested=num_speakers,
        )

        # Step 3: Build an exclusive transcription timeline. A concurrent region is
        # represented once with all active speaker IDs instead of being transcribed
        # separately for each speaker.
        _, raw_overlapping_segments_count, raw_overlapping_pairs_count = self._detect_overlaps(speaker_turns)
        transcription_turns = self._build_exclusive_transcription_turns(speaker_turns)
        overlapping_segments_count = sum(len(turn.speaker_ids) > 1 for turn in transcription_turns)
        overlapping_pairs_count = sum(
            len(turn.speaker_ids) * (len(turn.speaker_ids) - 1) // 2
            for turn in transcription_turns
            if len(turn.speaker_ids) > 1
        )
        logger.info(
            "Timeline consolidation: %d raw turns -> %d exclusive intervals; "
            "%d shared-speech intervals (%d speaker pairs); raw overlap=%d segments/%d pairs",
            len(speaker_turns),
            len(transcription_turns),
            overlapping_segments_count,
            overlapping_pairs_count,
            raw_overlapping_segments_count,
            raw_overlapping_pairs_count,
        )

        # Step 4: Load audio samples for slicing
        audio_data, _ = sf.read(str(audio_path), dtype="int16")
        pad_sec = target_padding_ms / 1000.0

        # Create temporary working directory for clip tracking
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        temp_dir_path = self.settings.output_dir / ".tmp_clips" / f"{rec_id}_{timestamp_str}"
        temp_dir_path.mkdir(parents=True, exist_ok=True)

        segments: List[SpeakerWiseSegment] = []
        successful_count = 0
        empty_count = 0
        failed_count = 0
        transcribe_start = time.perf_counter()

        try:
            # Step 5: Sequential exclusive slice extraction and Bodhan transcription
            for idx, turn in enumerate(transcription_turns):
                clip_start, clip_end = self._dynamic_clip_bounds(
                    transcription_turns,
                    idx,
                    pad_sec,
                    total_duration,
                )
                clip_dur = round(clip_end - clip_start, 3)

                start_sample = int(round(clip_start * sample_rate))
                end_sample = int(round(clip_end * sample_rate))
                slice_data = audio_data[start_sample:end_sample]
                sample_count = len(slice_data)

                # Write slice to in-memory bytes buffer
                buf = io.BytesIO()
                sf.write(buf, slice_data, sample_rate, format="WAV", subtype="PCM_16")
                buf.seek(0)
                clip_bytes = buf.read()

                # Optionally persist clip to temp directory for inspection/debugging
                if keep_temp_clips:
                    clip_file = temp_dir_path / f"turn_{idx:03d}_{turn.speaker_id}_{turn.start:.2f}_{turn.end:.2f}.wav"
                    with open(clip_file, "wb") as f:
                        f.write(clip_bytes)

                clip_name = f"{rec_id}_turn_{idx:03d}.wav"
                logger.info(
                    "[%d/%d] Transcribing turn %d [%s: %.2fs -> %.2fs] (clip: %.2fs, %d samples)...",
                    idx + 1,
                    len(transcription_turns),
                    idx,
                    turn.speaker_id,
                    turn.start,
                    turn.end,
                    clip_dur,
                    sample_count,
                )

                status, text, err_details = self._transcribe_clip_bytes(
                    clip_bytes=clip_bytes,
                    clip_name=clip_name,
                    lang=target_lang,
                )

                if status == "SUCCESS":
                    successful_count += 1
                elif status == "EMPTY":
                    empty_count += 1
                else:
                    failed_count += 1

                is_joint_speech = len(turn.speaker_ids) > 1
                seg = SpeakerWiseSegment(
                    segment_id=idx,
                    speaker_id=turn.speaker_id,
                    speaker_ids=list(turn.speaker_ids),
                    speaker_role="UNKNOWN",
                    start=turn.start,
                    end=turn.end,
                    duration=turn.duration,
                    clip_start=clip_start,
                    clip_end=clip_end,
                    clip_duration=clip_dur,
                    padding_ms=target_padding_ms,
                    text=text,
                    transcription_scope="exclusive_dynamic_padded_clip",
                    status=status,
                    error_details=err_details,
                    is_overlapping=is_joint_speech,
                    overlap_with_segments=[],
                    overlap_duration_seconds=turn.duration if is_joint_speech else 0.0,
                    words=None,
                    audio_samples=sample_count,
                )
                segments.append(seg)

        finally:
            if not keep_temp_clips and temp_dir_path.exists():
                shutil.rmtree(temp_dir_path, ignore_errors=True)

        transcribe_time = round(time.perf_counter() - transcribe_start, 2)
        total_proc_time = round(time.perf_counter() - start_time, 2)

        logger.info("Timing | Speech-to-text elapsed %.2f s", transcribe_time)
        logger.info("Timing | Diarization + speech-to-text elapsed %.2f s", diar_time + transcribe_time)
        print(f"[TIMING] Speech-to-text elapsed: {transcribe_time:.2f}s ({len(segments)} segments)")
        total_dt = diar_time + transcribe_time
        m_dt, s_dt = divmod(total_dt, 60)
        dt_fmt = f"{total_dt:.2f}s ({int(m_dt)}min {s_dt:04.1f}s)" if m_dt > 0 else f"{total_dt:.2f}s"
        print(f"[TIMING] Diarization + Speech-to-text total elapsed: {dt_fmt}\n")

        # Step 6: Compute Speaker Statistics
        speaker_stats = self._compute_speaker_stats(segments, total_duration)

        # Unique detected speakers
        detected_speakers = sorted({turn.speaker_id for turn in speaker_turns})

        # Overall transcript status
        if failed_count == 0:
            overall_status = "SUCCESS"
        elif successful_count > 0:
            overall_status = "PARTIAL"
        else:
            overall_status = "FAILED"

        # Concatenated full text
        full_text = " ".join(seg.text for seg in segments if seg.text.strip())

        # Build transcript object
        transcript = SpeakerWiseDiarizedTranscript(
            recording_id=rec_id,
            source_file=audio_path.name,
            duration=total_duration,
            num_speakers_detected=len(detected_speakers),
            num_speakers_requested=num_speakers,
            pipeline_type="speaker_wise_exclusive_timeline_transcription",
            transcription_scope="exclusive_dynamic_padded_clip",
            diarization_provider="pyannote_community_1_api",
            diarization_model=self.pyannote_client.model,
            diarization_endpoint=self.pyannote_client.endpoint_url,
            stt_provider="bodhan_ai",
            stt_model="bodhan-ai/indic-transcribe-flex:nemo",
            stt_endpoint=self.bodhan_transcribe_url,
            stt_lang=target_lang,
            padding_ms=target_padding_ms,
            total_turns_extracted=len(segments),
            successful_transcriptions=successful_count,
            empty_transcriptions=empty_count,
            failed_transcriptions=failed_count,
            overlapping_segments_count=overlapping_segments_count,
            overlapping_pairs_count=overlapping_pairs_count,
            processing_time_seconds=total_proc_time,
            diarization_time_seconds=diar_time,
            transcription_time_seconds=transcribe_time,
            segments=segments,
            speaker_stats=speaker_stats,
            full_transcript=full_text,
            status=overall_status,
            warnings=[
                f"Consolidated {len(speaker_turns)} raw diarization turns into "
                f"{len(transcription_turns)} exclusive transcription intervals.",
                "Concurrent speech is transcribed once and labeled with all active speaker IDs.",
            ],
        )

        # Step 7: Save outputs atomically to prevent mismatched JSON/TXT pairs
        target_json = out_dir / f"{rec_id}.json"
        target_txt = out_dir / f"{rec_id}.txt"
        tmp_json = out_dir / f"{rec_id}.json.tmp"
        tmp_txt = out_dir / f"{rec_id}.txt.tmp"

        try:
            transcript.save_json(tmp_json)
            transcript.save_txt(tmp_txt)
            # Atomically replace target files
            tmp_json.replace(target_json)
            tmp_txt.replace(target_txt)
        except Exception as exc:
            if tmp_json.exists():
                tmp_json.unlink(missing_ok=True)
            if tmp_txt.exists():
                tmp_txt.unlink(missing_ok=True)
            logger.error("Failed to save transcript files for %s: %s", rec_id, exc)
            raise exc

        logger.info(
            "Saved speaker-wise diarized transcript to %s and .txt (status=%s, turns=%d)",
            target_json,
            overall_status,
            len(segments),
        )

        return transcript

    def _compute_speaker_stats(
        self,
        segments: List[SpeakerWiseSegment],
        total_duration: float,
    ) -> List[SpeakerStats]:
        """
        Compute per-speaker aggregated talk-time and segment metrics.
        """
        by_speaker: Dict[str, List[SpeakerWiseSegment]] = {}
        for seg in segments:
            segment_speakers = seg.speaker_ids or [seg.speaker_id]
            for speaker_id in segment_speakers:
                if speaker_id != "OVERLAP":
                    by_speaker.setdefault(speaker_id, []).append(seg)

        stats: List[SpeakerStats] = []
        for spk_id in sorted(by_speaker.keys()):
            spk_segs = by_speaker[spk_id]
            total_words = sum(
                len(s.text.split())
                for s in spk_segs
                if s.text.strip() and len(s.speaker_ids or [s.speaker_id]) == 1
            )
            # Sum of true speech turn durations (end - start)
            total_talk_time = round(sum(s.duration for s in spk_segs), 3)
            talk_pct = round((total_talk_time / total_duration) * 100.0, 2) if total_duration > 0 else 0.0

            stats.append(
                SpeakerStats(
                    speaker_id=spk_id,
                    role="UNKNOWN",
                    total_segments=len(spk_segs),
                    total_words=total_words,
                    total_talk_time_seconds=total_talk_time,
                    talk_time_percentage=talk_pct,
                    first_segment_start=min(s.start for s in spk_segs),
                    last_segment_end=max(s.end for s in spk_segs),
                )
            )

        return stats

    def _save_speaker_diarization(
        self,
        speaker_turns: List[SpeakerTurn],
        recording_id: str,
        source_file: str,
        total_duration: float,
        diarization_time_seconds: Optional[float] = None,
        num_speakers_requested: Optional[int] = None,
        output_dir: Optional[Path] = None,
    ) -> Optional[Tuple[Path, Path]]:
        """
        Save pure speaker diarization JSON and companion TXT (without STT transcription text).
        """
        try:
            out_dir = output_dir or getattr(
                self.settings,
                "speaker_diarization_dir",
                self.settings.diarized_transcripts_dir / "speaker_diarization",
            )
            model = getattr(self.pyannote_client, "model", "pyannote/speaker-diarization-community-1")
            endpoint = getattr(self.pyannote_client, "endpoint_url", "http://122.170.2.205:7092/diarize")
            return save_pure_diarization(
                speaker_turns=speaker_turns,
                recording_id=recording_id,
                source_file=source_file,
                total_duration=total_duration,
                diarization_model=model,
                diarization_endpoint=endpoint,
                diarization_time_seconds=diarization_time_seconds,
                num_speakers_requested=num_speakers_requested,
                output_dir=out_dir,
            )
        except Exception as exc:
            logger.warning("Could not save pure speaker diarization for %s: %s", recording_id, exc)
            return None

