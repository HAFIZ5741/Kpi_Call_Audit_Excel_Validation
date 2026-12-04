"""
Speaker Role Classification Orchestrator (M4.5).

Coordinates the end-to-end speaker role classification workflow:
1. Ingests canonical M4 speaker-wise transcript JSON (from Pyannote + Bodhan).
2. Checks destination paths with atomic overwrite protection (default overwrite=False).
3. Constructs evidence-grounded multi-lingual prompt with overlap caveats.
4. Executes deterministic completion request against on-premise Qwen2.5-14B endpoint.
5. Applies strict domain validation, anti-bias heuristics, and safety safeguards.
6. Enriches all segment-level turns and speaker statistics with resolved business roles.
7. Saves formatted role-enriched JSON and companion human-readable TXT atomically.
"""

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.classification.llm_client import LLMClientError, QwenLLMClient
from app.classification.role_prompt import SYSTEM_PROMPT, build_user_prompt
from app.classification.role_schema import (
    RoleEnrichedSegment,
    RoleEnrichedTranscript,
    SpeakerRoleClassification,
)
from app.classification.role_validator import (
    create_fallback_classification,
    validate_classification,
)
from app.core.config import Settings, get_settings
from app.core.logging import timed_stage
from app.diarization.speaker_wise_schema import SpeakerWiseDiarizedTranscript

logger = logging.getLogger("call_audit.classification.role_classifier")


class RoleClassificationError(Exception):
    """Base exception for role classification errors."""
    pass


class OutputAlreadyExistsError(RoleClassificationError):
    """Raised when output files already exist and overwrite is False."""
    pass


class RoleClassifier:
    """
    Orchestrates automatic speaker role classification using on-prem Qwen LLM.
    """

    def __init__(
        self,
        llm_client: Optional[QwenLLMClient] = None,
        output_dir: Optional[Path] = None,
        settings: Optional[Settings] = None,
    ):
        self.settings = settings or get_settings()
        self.llm_client = llm_client or QwenLLMClient(settings=self.settings)
        self.output_dir = output_dir or getattr(self.settings, "ai_role_classification_dir", self.settings.role_enriched_transcripts_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @timed_stage("AI speaker role classification")
    def classify_transcript(
        self,
        speaker_wise_transcript: SpeakerWiseDiarizedTranscript,
        recording_id_override: Optional[str] = None,
        output_dir: Optional[Path] = None,
        overwrite: bool = False,
    ) -> Tuple[RoleEnrichedTranscript, Path, Path]:
        """
        Classify speaker roles and generate role-enriched transcript outputs.

        Args:
            speaker_wise_transcript: Validated SpeakerWiseDiarizedTranscript object
            recording_id_override: Optional override for recording_id
            output_dir: Optional override for output directory
            overwrite: If True, allow replacing existing JSON/TXT files.
                      If False and outputs exist, raises OutputAlreadyExistsError.

        Returns:
            Tuple of (RoleEnrichedTranscript, json_path, txt_path)
        """
        target_dir = output_dir or self.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        recording_id = recording_id_override or speaker_wise_transcript.recording_id
        json_output_path = target_dir / f"{recording_id}.json"
        txt_output_path = target_dir / f"{recording_id}.txt"

        # Overwrite Protection
        if not overwrite:
            existing = []
            if json_output_path.exists():
                existing.append(str(json_output_path))
            if txt_output_path.exists():
                existing.append(str(txt_output_path))
            if existing:
                raise OutputAlreadyExistsError(
                    f"Refusing to overwrite existing outputs without --overwrite flag: {', '.join(existing)}"
                )

        logger.info(
            "Starting role classification for %s (%d turns, %d speakers)",
            recording_id,
            len(speaker_wise_transcript.segments),
            len(speaker_wise_transcript.speaker_ids),
        )

        # Build prompt
        user_prompt = build_user_prompt(speaker_wise_transcript)

        # Invoke LLM
        try:
            raw_response = self.llm_client.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_tokens=1000,
            )
            # Validate and calibrate
            speaker_roles, summary, requires_review, review_reasons = validate_classification(
                raw_response=raw_response,
                transcript=speaker_wise_transcript,
            )
        except Exception as e:
            logger.error("LLM role classification failed for %s: %s. Using fallback.", recording_id, e)
            speaker_roles, summary, requires_review, review_reasons = create_fallback_classification(
                transcript=speaker_wise_transcript,
                fallback_reason=f"LLM API Error: {str(e)}",
            )

        # Build role lookup map
        role_map: Dict[str, str] = {sr.speaker_id: sr.role for sr in speaker_roles}

        # Enrich segments
        enriched_segments: List[RoleEnrichedSegment] = []
        for seg in speaker_wise_transcript.segments:
            seg_dict = seg.model_dump()
            assigned_role = role_map.get(seg.speaker_id, "UNKNOWN")
            seg_dict["speaker_role"] = assigned_role
            enriched_segments.append(RoleEnrichedSegment.model_validate(seg_dict))

        # Enrich speaker stats
        enriched_speaker_stats: List[Dict[str, Any]] = []
        for spk in speaker_wise_transcript.speaker_stats:
            spk_dict = spk.model_dump()
            spk_dict["role"] = role_map.get(spk.speaker_id, "UNKNOWN")
            enriched_speaker_stats.append(spk_dict)

        # Construct Canonical RoleEnrichedTranscript
        enriched_transcript = RoleEnrichedTranscript(
            recording_id=recording_id,
            source_file=speaker_wise_transcript.source_file,
            source_speaker_wise_json=str(
                getattr(speaker_wise_transcript, "_source_path", f"{recording_id}.json")
            ),
            classification_model=self.llm_client.model,
            classification_timestamp=datetime.now(timezone.utc).isoformat(),
            duration=speaker_wise_transcript.duration,
            num_speakers_detected=len(speaker_wise_transcript.speaker_ids),
            speaker_roles=speaker_roles,
            classification_summary=summary,
            requires_manual_review=requires_review,
            review_reasons=review_reasons,
            total_turns=len(speaker_wise_transcript.segments),
            overlapping_segments_count=speaker_wise_transcript.overlapping_segments_count,
            overlapping_pairs_count=speaker_wise_transcript.overlapping_pairs_count,
            segments=enriched_segments,
            speaker_stats=enriched_speaker_stats,
        )

        # Atomic persistence of both JSON and TXT
        self._atomic_save_outputs(
            transcript=enriched_transcript,
            json_path=json_output_path,
            txt_path=txt_output_path,
        )

        logger.info(
            "Successfully saved role-enriched outputs for %s:\n  JSON: %s\n  TXT:  %s",
            recording_id,
            json_output_path,
            txt_output_path,
        )

        return enriched_transcript, json_output_path, txt_output_path

    def _atomic_save_outputs(
        self,
        transcript: RoleEnrichedTranscript,
        json_path: Path,
        txt_path: Path,
    ) -> None:
        """
        Atomically write both JSON and TXT outputs. If writing either fails,
        temporary files are cleaned up and original outputs remain untouched.
        """
        temp_dir = json_path.parent
        tmp_json = temp_dir / f"{json_path.name}.tmp_{os.getpid()}"
        tmp_txt = temp_dir / f"{txt_path.name}.tmp_{os.getpid()}"

        try:
            transcript.save_json(tmp_json)
            transcript.save_txt(tmp_txt)

            # Atomic rename / replace
            tmp_json.replace(json_path)
            tmp_txt.replace(txt_path)
        except Exception as e:
            if tmp_json.exists():
                tmp_json.unlink()
            if tmp_txt.exists():
                tmp_txt.unlink()
            raise RoleClassificationError(f"Failed to atomically save outputs: {e}") from e

    def classify_file(
        self,
        input_json_path: Path,
        recording_id_override: Optional[str] = None,
        output_dir: Optional[Path] = None,
        overwrite: bool = False,
    ) -> Tuple[RoleEnrichedTranscript, Path, Path]:
        """
        Load speaker-wise transcript from JSON file and classify roles.
        """
        if not input_json_path.exists():
            raise FileNotFoundError(f"Input speaker-wise transcript not found: {input_json_path}")

        transcript = SpeakerWiseDiarizedTranscript.from_json(input_json_path)
        # Store source path for audit reference
        transcript._source_path = str(input_json_path)  # type: ignore

        return self.classify_transcript(
            speaker_wise_transcript=transcript,
            recording_id_override=recording_id_override,
            output_dir=output_dir,
            overwrite=overwrite,
        )
