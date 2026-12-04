"""
Transcript Preprocessor and Quality Diagnostic Module for M5 KPI Validation.

Performs rigorous structural and content diagnostics on the ingested transcript:
- Verifies timestamp monotonicity and non-negative durations.
- Identifies out-of-order turns and temporal gaps.
- Tallies empty speech turns, overlapping segments, and UNKNOWN speaker roles.
- Flags potential diarization or attribution issues (e.g. missing RM or single speaker).
- Produces a validated TranscriptQualitySummary without modifying the underlying turns.
"""

import logging
from typing import List, Tuple

from app.kpi_validation.schema import TranscriptQualitySummary
from app.kpi_validation.transcript_loader import StandardizedTranscript

logger = logging.getLogger("call_audit.kpi_validation.transcript_preprocessor")


class TranscriptPreprocessor:
    """Performs structural verification and quality diagnostics on standardized transcripts."""

    @classmethod
    def evaluate_quality(cls, transcript: StandardizedTranscript) -> TranscriptQualitySummary:
        """
        Evaluate structural integrity and linguistic completeness of the transcript.
        """
        flags: List[str] = []
        segments = transcript.segments
        total_segments = len(segments)

        if total_segments == 0:
            flags.append("EMPTY_TRANSCRIPT: No speech segments present in transcript")
            return TranscriptQualitySummary(
                total_segments=0,
                total_speakers=0,
                unknown_speaker_count=0,
                unknown_role_segments_count=0,
                overlapping_segment_count=0,
                empty_segment_count=0,
                transcript_quality_flags=flags,
                transcript_quality_summary="Critical failure: Transcript contains zero speech turns.",
            )

        empty_segments = 0
        overlapping_segments = 0
        unknown_role_segments = 0
        timestamp_anomalies = 0
        out_of_order_turns = 0
        large_gaps = 0

        prev_end = 0.0

        for idx, turn in enumerate(segments):
            # Check empty or whitespace text
            if not turn.text or not turn.text.strip():
                empty_segments += 1

            # Check overlap
            if turn.is_overlapping:
                overlapping_segments += 1

            # Check role
            if turn.speaker_role == "UNKNOWN":
                unknown_role_segments += 1

            # Check timestamp validity
            if turn.end < turn.start or turn.duration < 0:
                timestamp_anomalies += 1
                logger.warning(
                    "Invalid timestamps in seg #%s [%s]: start=%.3f, end=%.3f",
                    turn.segment_id,
                    turn.speaker_id,
                    turn.start,
                    turn.end,
                )

            # Check chronological ordering
            if idx > 0 and turn.start < prev_end - 5.0 and not turn.is_overlapping:
                out_of_order_turns += 1

            # Detect large unexplained gaps (> 30s)
            if idx > 0 and (turn.start - prev_end) > 30.0:
                large_gaps += 1

            prev_end = max(prev_end, turn.end)

        # Speaker role diagnostics
        unknown_speakers = sum(
            1 for spk, role in transcript.speaker_roles.items() if role == "UNKNOWN"
        )
        has_rm = any(role == "RM" for role in transcript.speaker_roles.values())
        has_customer = any(role == "CUSTOMER" for role in transcript.speaker_roles.values())

        if not has_rm:
            flags.append("NO_RM_DETECTED: No speaker classified as Relationship Manager (RM)")

        if not has_customer:
            flags.append("NO_CUSTOMER_DETECTED: No speaker classified as Customer")

        if transcript.num_speakers_detected < 2:
            flags.append(f"SINGLE_SPEAKER_CALL: Only {transcript.num_speakers_detected} speaker detected")

        if empty_segments > 0:
            pct_empty = (empty_segments / total_segments) * 100.0
            if pct_empty > 25.0:
                flags.append(f"HIGH_EMPTY_TURNS: {empty_segments}/{total_segments} turns ({pct_empty:.1f}%) have empty text")

        if overlapping_segments > 0:
            pct_overlap = (overlapping_segments / total_segments) * 100.0
            if pct_overlap > 40.0:
                flags.append(f"HIGH_OVERLAP: {overlapping_segments}/{total_segments} turns ({pct_overlap:.1f}%) have overlapping speech")

        if unknown_role_segments > 0:
            pct_unk = (unknown_role_segments / total_segments) * 100.0
            if pct_unk > 30.0:
                flags.append(f"FREQUENT_UNKNOWN_ROLES: {unknown_role_segments}/{total_segments} turns ({pct_unk:.1f}%) have UNKNOWN role")

        if timestamp_anomalies > 0:
            flags.append(f"TIMESTAMP_ANOMALIES: {timestamp_anomalies} turn(s) have invalid timestamps (end < start)")

        if out_of_order_turns > 0:
            flags.append(f"OUT_OF_ORDER_TURNS: {out_of_order_turns} turn(s) appear out of chronological sequence")

        # Synthesize qualitative summary
        if not flags:
            summary_desc = (
                f"Transcript is complete and structurally sound ({total_segments} turns, "
                f"{transcript.num_speakers_detected} speakers, {overlapping_segments} overlaps)."
            )
        else:
            summary_desc = (
                f"Transcript processed with {len(flags)} diagnostic flag(s): {'; '.join(flags)}."
            )

        return TranscriptQualitySummary(
            total_segments=total_segments,
            total_speakers=transcript.num_speakers_detected,
            unknown_speaker_count=unknown_speakers,
            unknown_role_segments_count=unknown_role_segments,
            overlapping_segment_count=overlapping_segments,
            empty_segment_count=empty_segments,
            transcript_quality_flags=flags,
            transcript_quality_summary=summary_desc,
        )
