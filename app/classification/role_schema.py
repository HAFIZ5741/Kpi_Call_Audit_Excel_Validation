"""
Pydantic Schemas for M4.5 Speaker Role Classification and Enriched Transcripts.

Defines validated data models for:
- SpeakerRoleClassification: Individual speaker attribution (RM, CUSTOMER, UNKNOWN) with
  supporting evidence, concise reasoning, confidence level, and review flags.
- RoleEnrichedSegment: Individual transcript turn retaining all Pyannote/Bodhan metadata
  with populated `speaker_role`.
- RoleEnrichedTranscript: Canonical output schema combining conversation metadata,
  speaker classification results, and the fully enriched transcript.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


RoleType = Literal["RM", "CUSTOMER", "UNKNOWN"]
ConfidenceType = Literal["HIGH", "MEDIUM", "LOW"]


class SpeakerRoleClassification(BaseModel):
    """
    Business role classification for an individual diarized speaker.
    """

    speaker_id: str = Field(description="Speaker label (e.g. 'SPEAKER_00', 'SPEAKER_01')")
    role: RoleType = Field(
        description="Assigned role: strictly 'RM', 'CUSTOMER', or 'UNKNOWN'",
    )
    evidence: List[str] = Field(
        default_factory=list,
        description="Supporting transcript excerpts with timestamps justifying the role classification",
    )
    reasoning: str = Field(
        description="Concise rationale explaining the assignment based on dialogue evidence",
    )
    confidence_level: ConfidenceType = Field(
        description="Evidence-based confidence level: strictly 'HIGH', 'MEDIUM', or 'LOW'",
    )
    requires_manual_review: bool = Field(
        default=False,
        description="Flag indicating if manual review by an auditor is necessary",
    )
    review_reason: Optional[str] = Field(
        default=None,
        description="Explanation of why manual review was flagged, if applicable",
    )

    @field_validator("role", mode="before")
    @classmethod
    def normalize_role(cls, v: Any) -> str:
        if isinstance(v, str):
            v_upper = v.strip().upper()
            if v_upper in {"RM", "RELATIONSHIP_MANAGER", "EXECUTIVE", "AGENT"}:
                return "RM"
            if v_upper in {"CUSTOMER", "CLIENT", "CALLER"}:
                return "CUSTOMER"
            return "UNKNOWN"
        return "UNKNOWN"

    @field_validator("confidence_level", mode="before")
    @classmethod
    def normalize_confidence(cls, v: Any) -> str:
        if isinstance(v, str):
            v_upper = v.strip().upper()
            if v_upper in {"HIGH", "MEDIUM", "LOW"}:
                return v_upper
        return "LOW"


class RoleEnrichedSegment(BaseModel):
    """
    A single diarized speech turn with Bodhan transcription and populated business role.
    Retains all original Pyannote speech timestamps and clip extraction boundaries.
    """

    segment_id: int = Field(description="Sequential zero-indexed segment identifier")
    speaker_id: str = Field(description="Speaker label (e.g. 'SPEAKER_00')")
    speaker_ids: List[str] = Field(
        default_factory=list,
        description="All real speakers active in this interval when speaker_id is OVERLAP",
    )
    speaker_role: RoleType = Field(
        default="UNKNOWN",
        description="Business role: 'RM', 'CUSTOMER', or 'UNKNOWN'",
    )
    start: float = Field(description="True speech start time in seconds from Pyannote")
    end: float = Field(description="True speech end time in seconds from Pyannote")
    duration: float = Field(description="True speech duration in seconds")

    clip_start: float = Field(description="Padded audio clip start time in seconds sent to Bodhan")
    clip_end: float = Field(description="Padded audio clip end time in seconds sent to Bodhan")
    clip_duration: float = Field(description="Padded audio clip duration in seconds")
    padding_ms: float = Field(default=200.0, description="Maximum boundary padding; actual padding may be capped between neighboring clips")

    text: str = Field(default="", description="Transcribed text from Bodhan AI")
    transcription_scope: str = Field(
        default="padded_clip",
        description="Transcription scope; new outputs use exclusive dynamic padded clips.",
    )
    status: str = Field(
        default="SUCCESS",
        description="Turn processing status: 'SUCCESS', 'EMPTY', or 'FAILED'",
    )
    error_details: Optional[str] = Field(
        default=None,
        description="Error details if transcription failed or empty",
    )

    is_overlapping: bool = Field(
        default=False,
        description="Whether this speech turn overlaps in time with any other speaker turn",
    )
    overlap_with_segments: List[int] = Field(
        default_factory=list,
        description="List of segment_ids that overlap with this turn",
    )
    overlap_duration_seconds: float = Field(
        default=0.0,
        description="Total duration in seconds of overlap with other turns",
    )

    words: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Explicitly null: Bodhan AI does not provide word-level timestamps",
    )
    audio_samples: int = Field(
        default=0,
        description="Exact count of 16kHz audio samples extracted for this clip",
    )


class RoleEnrichedTranscript(BaseModel):
    """
    Canonical M4.5 role-enriched transcript.
    Combines recording metadata, speaker classification outcomes, validation audit trail,
    and all original diarized segments with business roles attached.
    """

    recording_id: str = Field(description="Unique identifier for the recording")
    source_file: str = Field(description="Original audio filename")
    source_speaker_wise_json: str = Field(
        description="Relative or absolute path to the source M4 speaker-wise transcript JSON"
    )
    classification_model: str = Field(
        default="qwen2.5-14b-instruct",
        description="LLM model identifier used for role classification",
    )
    classification_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 UTC timestamp of classification",
    )

    duration: float = Field(description="Total audio duration in seconds")
    num_speakers_detected: int = Field(description="Total distinct speakers detected in audio")

    speaker_roles: List[SpeakerRoleClassification] = Field(
        description="Per-speaker role classifications with evidence, reasoning, and confidence",
    )
    classification_summary: str = Field(
        description="Concise executive summary of conversation role attribution",
    )
    requires_manual_review: bool = Field(
        default=False,
        description="True if any speaker role is ambiguous, conflicting, low confidence, or unverified",
    )
    review_reasons: List[str] = Field(
        default_factory=list,
        description="Specific reasons flagging the recording for manual auditor review",
    )

    total_turns: int = Field(description="Total speech turns across all speakers")
    overlapping_segments_count: int = Field(description="Total segments with speech overlap")
    overlapping_pairs_count: int = Field(description="Total distinct overlapping segment pairs")

    segments: List[RoleEnrichedSegment] = Field(
        default_factory=list,
        description="Chronologically ordered segments with updated speaker_role",
    )
    speaker_stats: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Speaker-level statistics with updated role attribute",
    )

    def get_role_for_speaker(self, speaker_id: str) -> str:
        """Retrieve classified role for a specific speaker_id."""
        for sr in self.speaker_roles:
            if sr.speaker_id == speaker_id:
                return sr.role
        return "UNKNOWN"

    @property
    def labeled_transcript(self) -> str:
        """Full transcript formatted with timestamps, speaker IDs, and classified roles."""
        lines = []
        for seg in self.segments:
            st_m, st_s = divmod(seg.start, 60)
            en_m, en_s = divmod(seg.end, 60)
            time_str = f"[{int(st_m):02d}:{st_s:05.2f} -> {int(en_m):02d}:{en_s:05.2f}]"
            overlap_tag = " [OVERLAP]" if seg.is_overlapping else ""
            status_tag = f" [{seg.status}]" if seg.status != "SUCCESS" else ""
            role_label = seg.speaker_role
            display_speaker = " + ".join(seg.speaker_ids) if len(seg.speaker_ids) > 1 else seg.speaker_id
            lines.append(
                f"{time_str} [{display_speaker}] ({role_label}){overlap_tag}{status_tag}: {seg.text}"
            )
        return "\n".join(lines)

    def save_json(self, output_path: Path) -> Path:
        """Save formatted JSON (indent=2, ensure_ascii=False)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(self.model_dump_json(indent=2))
        return output_path

    def save_txt(self, output_path: Path) -> Path:
        """Save companion readable text transcript with timestamps and classified roles."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("=== ROLE-ENRICHED DIARIZED TRANSCRIPT ===\n")
            f.write(f"Recording ID: {self.recording_id}\n")
            f.write(f"Source Audio: {self.source_file}\n")
            f.write(f"Duration: {self.duration:.2f}s\n")
            f.write(f"Classification Model: {self.classification_model}\n")
            f.write(f"Classification Time: {self.classification_timestamp}\n")
            f.write(f"Requires Manual Review: {'YES' if self.requires_manual_review else 'NO'}\n")
            if self.review_reasons:
                f.write(f"Review Reasons: {'; '.join(self.review_reasons)}\n")
            f.write(f"Classification Summary: {self.classification_summary}\n\n")

            f.write("=== SPEAKER ROLE ASSIGNMENTS ===\n")
            for sr in self.speaker_roles:
                rev_str = f" [NEEDS REVIEW: {sr.review_reason}]" if sr.requires_manual_review else ""
                f.write(f"- {sr.speaker_id}: {sr.role} (Confidence: {sr.confidence_level}){rev_str}\n")
                f.write(f"  Reasoning: {sr.reasoning}\n")
                if sr.evidence:
                    f.write("  Evidence Excerpts:\n")
                    for ev in sr.evidence:
                        f.write(f"    * {ev}\n")
            f.write("\n" + "=" * 60 + "\n\n")

            f.write("=== CONVERSATION TRANSCRIPT ===\n\n")
            f.write(self.labeled_transcript)
            f.write("\n\n" + "=" * 60 + "\n")
            f.write("=== SPEAKER STATISTICS ===\n")
            for spk in self.speaker_stats:
                spk_id = spk.get("speaker_id", "UNKNOWN")
                role = spk.get("role", "UNKNOWN")
                turns = spk.get("total_segments", 0)
                words = spk.get("total_words", 0)
                talk_time = spk.get("total_talk_time_seconds", 0.0)
                pct = spk.get("talk_time_percentage", 0.0)
                f.write(f"[{spk_id}] ({role}): {turns} turns | {words} words | {talk_time:.2f}s ({pct:.1f}%)\n")

        return output_path

    @classmethod
    def from_json(cls, file_path: Path) -> "RoleEnrichedTranscript":
        """Load and validate a role-enriched transcript from a JSON file."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.model_validate(data)
