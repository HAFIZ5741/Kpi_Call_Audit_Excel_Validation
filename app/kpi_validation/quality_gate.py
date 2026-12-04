"""
Quality-Driven Manual Review Gate for M5 KPI Compliance Validation.

Phase H2 – Deterministic System-Level Quality Gate.

Independently enforces manual auditor review based on transcript and evidence quality:
1. Global Transcript Quality Gate:
   - HIGH_OVERLAP (>40% of speech turns overlapping)
   - NO_RM_DETECTED (no Relationship Manager identified in conversation)
   - NO_CUSTOMER_DETECTED / SINGLE_SPEAKER_CALL (lacks verified two-party dialogue)
   - TIMESTAMP_ANOMALIES (turn end precedes start or negative duration)
   - HIGH_EMPTY_TURNS (>25% empty speech turns)
   - FREQUENT_UNKNOWN_ROLES (>30% of turns with UNKNOWN role)
   - EMPTY_TRANSCRIPT (zero segments present)

2. Per-KPI and Evidence-Level Quality Gate:
   - INSUFFICIENT_EVIDENCE verdicts
   - UNVERIFIED quotes (quote verification failure)
   - INVALID_SEGMENT_ID (non-existent/fabricated segment reference)
   - Speaker ID, role, or timestamp mismatches
   - Unresolved UNKNOWN speaker roles in cited evidence
   - Overlapping speech turns cited in CONFIRMED_VIOLATION evidence

3. System Override Guarantee:
   - The LLM cannot override mandatory review conditions.
   - Original LLM verdicts are preserved (CONFIRMED_VIOLATION is not rewritten
     merely because transcript quality is poor).
   - Generates deduplicated, specific, understandable review reasons.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from app.kpi_validation.kpi_rules import ACTIVE_KPI_NAMES
from app.kpi_validation.schema import (
    KPIEvidenceItem,
    KPIValidationResultItem,
    TranscriptQualitySummary,
)
from app.kpi_validation.transcript_loader import StandardizedTranscript

logger = logging.getLogger("call_audit.kpi_validation.quality_gate")


# Thresholds for severity classification
MANDATORY_OVERLAP_RATIO = 0.40
MANDATORY_EMPTY_TURNS_RATIO = 0.25
MANDATORY_UNKNOWN_ROLES_RATIO = 0.30


@dataclass
class QualityGateResult:
    """Outcome of evaluating deterministic manual-review rules."""

    kpi_results: List[KPIValidationResultItem]
    manual_review_required: bool
    review_reasons: List[str]
    evidence_integrity_issues: List[str]
    triggered_rules: List[str] = field(default_factory=list)


class QualityGate:
    """
    Deterministic Quality Gate enforcing system-level manual review rules.

    Executes after LLM response parsing and evidence verification to ensure
    poor transcript quality, unverified evidence, or contradictory metadata
    cannot be silently accepted without human auditor escalation.
    """

    @classmethod
    def evaluate(
        cls,
        kpi_results: List[KPIValidationResultItem],
        quality_summary: TranscriptQualitySummary,
        transcript: StandardizedTranscript,
        initial_review_required: bool = False,
        initial_review_reasons: Optional[List[str]] = None,
        evidence_integrity_issues: Optional[List[str]] = None,
    ) -> QualityGateResult:
        """
        Evaluate deterministic manual-review rules across global transcript quality
        and per-KPI evidence integrity.

        Args:
            kpi_results: List of KPIValidationResultItem parsed from model response.
            quality_summary: TranscriptQualitySummary from TranscriptPreprocessor.
            transcript: Authoritative StandardizedTranscript.
            initial_review_required: Whether parser or LLM initially requested review.
            initial_review_reasons: Initial review reasons from parser.
            evidence_integrity_issues: List of evidence integrity issues from parser.

        Returns:
            QualityGateResult with updated KPI items, overall review status, and reasons.
        """
        real_turns_by_id = {t.segment_id: t for t in transcript.segments}

        triggered_rules: List[str] = []
        global_transcript_reasons: List[str] = []
        all_review_reasons: List[str] = []
        integrity_issues = list(evidence_integrity_issues or [])

        # Preserve any initial parser-level review reasons (excluding KPI-prefixed ones which we rebuild)
        if initial_review_reasons:
            for r in initial_review_reasons:
                if not any(r.startswith(f"{kpi}:") for kpi in ACTIVE_KPI_NAMES):
                    if r not in all_review_reasons:
                        all_review_reasons.append(r)

        # =========================================================================
        # 1. GLOBAL TRANSCRIPT QUALITY GATE (Call-Level Mandatory Conditions)
        # =========================================================================
        total_segments = quality_summary.total_segments
        flags = quality_summary.transcript_quality_flags

        # Rule 1.1: Empty Transcript
        if total_segments == 0 or any("EMPTY_TRANSCRIPT" in f for f in flags):
            msg = "Transcript quality: Transcript contains zero speech turns."
            global_transcript_reasons.append(msg)
            triggered_rules.append("EMPTY_TRANSCRIPT")

        # Rule 1.2: High Speech Overlap (>40% of turns)
        has_high_overlap = any("HIGH_OVERLAP" in f for f in flags)
        if not has_high_overlap and total_segments > 0:
            overlap_pct = (quality_summary.overlapping_segment_count / total_segments) * 100.0
            if overlap_pct > (MANDATORY_OVERLAP_RATIO * 100.0):
                has_high_overlap = True

        if has_high_overlap:
            overlap_pct = (
                (quality_summary.overlapping_segment_count / total_segments) * 100.0
                if total_segments > 0 else 0.0
            )
            msg = (
                f"Transcript quality: High speech overlap detected "
                f"({quality_summary.overlapping_segment_count}/{total_segments} turns, "
                f"{overlap_pct:.1f}%), risking obscured or contaminated dialogue."
            )
            global_transcript_reasons.append(msg)
            triggered_rules.append("HIGH_OVERLAP")

        # Rule 1.3: No Relationship Manager (RM) Detected
        has_rm = any("NO_RM_DETECTED" in f for f in flags)
        if not has_rm:
            has_rm_role = any(role == "RM" for role in transcript.speaker_roles.values())
            if not has_rm_role:
                has_rm = True

        if has_rm:
            msg = "Transcript quality: No Relationship Manager (RM) identified in conversation."
            global_transcript_reasons.append(msg)
            triggered_rules.append("NO_RM_DETECTED")

        # Rule 1.4: No Customer Detected or Single Speaker Call
        has_single_spk = any("SINGLE_SPEAKER_CALL" in f for f in flags) or (transcript.num_speakers_detected < 2)
        has_no_cust = any("NO_CUSTOMER_DETECTED" in f for f in flags)

        if has_single_spk or has_no_cust:
            spk_desc = "Single speaker detected" if has_single_spk else "No Customer identified"
            msg = f"Transcript quality: Call lacks verified two-party dialogue ({spk_desc})."
            global_transcript_reasons.append(msg)
            triggered_rules.append("LACKS_TWO_PARTY_DIALOGUE")

        # Rule 1.5: Timestamp Anomalies (end < start or negative duration)
        if any("TIMESTAMP_ANOMALIES" in f for f in flags):
            msg = "Transcript quality: Invalid timestamps detected (speech turn end time precedes start time)."
            global_transcript_reasons.append(msg)
            triggered_rules.append("TIMESTAMP_ANOMALIES")

        # Rule 1.6: High Empty Turns (>25%)
        if any("HIGH_EMPTY_TURNS" in f for f in flags):
            msg = (
                f"Transcript quality: High proportion of empty speech turns "
                f"({quality_summary.empty_segment_count}/{total_segments} turns), "
                f"indicating missing audio transcription."
            )
            global_transcript_reasons.append(msg)
            triggered_rules.append("HIGH_EMPTY_TURNS")

        # Rule 1.7: Frequent UNKNOWN Roles (>30% of turns)
        if any("FREQUENT_UNKNOWN_ROLES" in f for f in flags):
            msg = (
                f"Transcript quality: Frequent UNKNOWN speaker roles "
                f"({quality_summary.unknown_role_segments_count}/{total_segments} turns), "
                f"creating role attribution uncertainty."
            )
            global_transcript_reasons.append(msg)
            triggered_rules.append("FREQUENT_UNKNOWN_ROLES")

        global_review_mandatory = len(global_transcript_reasons) > 0

        # Add global reasons to overall list
        for g_reason in global_transcript_reasons:
            if g_reason not in all_review_reasons:
                all_review_reasons.append(g_reason)

        # =========================================================================
        # 2. PER-KPI AND EVIDENCE-LEVEL QUALITY GATE
        # =========================================================================
        updated_kpis: List[KPIValidationResultItem] = []

        for kpi in kpi_results:
            kpi_reasons: List[str] = []
            kpi_needs_review = False

            # If global transcript quality is compromised, all KPIs require manual review
            if global_review_mandatory:
                kpi_needs_review = True
                for g_reason in global_transcript_reasons:
                    kpi_reasons.append(g_reason)

            # Preserve any existing review reason on the KPI from parser
            if kpi.review_reason:
                for existing_r in kpi.review_reason.split("; "):
                    existing_r = existing_r.strip()
                    if existing_r and existing_r not in kpi_reasons:
                        kpi_reasons.append(existing_r)
                        kpi_needs_review = True

            # Preserve LLM-requested review if LLM explicitly flagged it
            if kpi.manual_review_required:
                kpi_needs_review = True

            # Rule 2.1: INSUFFICIENT_EVIDENCE verdict always requires manual review
            if kpi.verdict == "INSUFFICIENT_EVIDENCE":
                reason = "Verdict is INSUFFICIENT_EVIDENCE: compliance outcome could not be reliably determined."
                if reason not in kpi_reasons:
                    kpi_reasons.append(reason)
                kpi_needs_review = True
                triggered_rules.append(f"{kpi.kpi_name}:INSUFFICIENT_EVIDENCE")

            # Rule 2.2: CONFIRMED_VIOLATION with zero evidence citations
            if kpi.verdict == "CONFIRMED_VIOLATION" and len(kpi.evidence) == 0:
                reason = "Marked as CONFIRMED_VIOLATION without any evidence citations."
                if reason not in kpi_reasons:
                    kpi_reasons.append(reason)
                kpi_needs_review = True
                triggered_rules.append(f"{kpi.kpi_name}:VIOLATION_WITHOUT_EVIDENCE")

            # Check all evidence items (evidence + counter_evidence)
            all_items = list(kpi.evidence) + list(kpi.counter_evidence)

            for ev in all_items:
                seg_id = ev.segment_id

                # Rule 2.3: Quote Verification Failure (UNVERIFIED)
                if ev.quote_verification_status == "UNVERIFIED":
                    reason = f"Evidence quote in segment #{seg_id} could not be verified against source transcript."
                    if reason not in kpi_reasons:
                        kpi_reasons.append(reason)
                    kpi_needs_review = True
                    triggered_rules.append(f"{kpi.kpi_name}:QUOTE_UNVERIFIED")

                # Rule 2.4: Invalid Segment ID (Fabricated Reference)
                if ev.quote_verification_status == "INVALID_SEGMENT_ID":
                    reason = f"Evidence cites non-existent/fabricated segment #{seg_id}."
                    if reason not in kpi_reasons:
                        kpi_reasons.append(reason)
                    kpi_needs_review = True
                    triggered_rules.append(f"{kpi.kpi_name}:INVALID_SEGMENT_ID")

                # Rule 2.5: Speaker ID Mismatch
                if ev.has_speaker_id_mismatch:
                    source_spk = ev.source_speaker_id or ev.speaker_id
                    reason = f"Speaker attribution mismatch in segment #{seg_id} (source speaker is {source_spk})."
                    if reason not in kpi_reasons:
                        kpi_reasons.append(reason)
                    kpi_needs_review = True
                    triggered_rules.append(f"{kpi.kpi_name}:SPEAKER_ID_MISMATCH")

                # Rule 2.6: Speaker Role Mismatch
                if ev.has_speaker_role_mismatch:
                    source_role = ev.source_speaker_role or ev.speaker_role
                    reason = f"Speaker role mismatch in segment #{seg_id} (source role is {source_role})."
                    if reason not in kpi_reasons:
                        kpi_reasons.append(reason)
                    kpi_needs_review = True
                    triggered_rules.append(f"{kpi.kpi_name}:SPEAKER_ROLE_MISMATCH")

                # Rule 2.7: Timestamp Mismatch
                if ev.has_timestamp_mismatch:
                    reason = f"Timestamp mismatch in segment #{seg_id} (source timestamps are [{ev.start_time}->{ev.end_time}])."
                    if reason not in kpi_reasons:
                        kpi_reasons.append(reason)
                    kpi_needs_review = True
                    triggered_rules.append(f"{kpi.kpi_name}:TIMESTAMP_MISMATCH")

                # Rule 2.8: Unresolved UNKNOWN Speaker Role in Evidence
                real_turn = real_turns_by_id.get(seg_id)
                turn_role = real_turn.speaker_role if real_turn else ev.speaker_role
                if turn_role == "UNKNOWN" or ev.speaker_role == "UNKNOWN":
                    reason = f"Evidence segment #{seg_id} has UNKNOWN speaker role; conduct cannot be authoritatively attributed."
                    if reason not in kpi_reasons:
                        kpi_reasons.append(reason)
                    kpi_needs_review = True
                    triggered_rules.append(f"{kpi.kpi_name}:UNKNOWN_ROLE_IN_EVIDENCE")

                # Rule 2.9: Overlapping Speech in Violation Evidence
                if kpi.verdict == "CONFIRMED_VIOLATION" and ev in kpi.evidence:
                    if real_turn and real_turn.is_overlapping:
                        reason = (
                            f"Violation evidence segment #{seg_id} contains overlapping speech ([OVERLAP]), "
                            f"risking cross-talk contamination."
                        )
                        if reason not in kpi_reasons:
                            kpi_reasons.append(reason)
                        kpi_needs_review = True
                        triggered_rules.append(f"{kpi.kpi_name}:OVERLAPPING_VIOLATION_EVIDENCE")

            # Deduplicate reasons while preserving insertion order
            seen_reasons: Set[str] = set()
            deduped_reasons: List[str] = []
            for r in kpi_reasons:
                if r not in seen_reasons:
                    seen_reasons.add(r)
                    deduped_reasons.append(r)

            # Build updated KPI result item (preserving original verdict and evidence)
            combined_reason_str = "; ".join(deduped_reasons) if deduped_reasons else None
            updated_kpi = KPIValidationResultItem(
                processing_status=kpi.processing_status,
                kpi_name=kpi.kpi_name,
                original_model_verdict=kpi.original_model_verdict,
                extracted_events=kpi.extracted_events,
                evidence_quality=kpi.evidence_quality,
                verdict=kpi.verdict,  # Strictly preserve original verdict
                confidence=kpi.confidence,
                explanation=kpi.explanation,
                evidence=kpi.evidence,
                counter_evidence=kpi.counter_evidence,
                manual_review_required=kpi_needs_review,
                review_reason=combined_reason_str,
            )
            updated_kpis.append(updated_kpi)

            # Add to overall review reasons with KPI prefix if not already present
            if kpi_needs_review and deduped_reasons:
                for r in deduped_reasons:
                    # If it's already a global reason, it's already added without prefix
                    if r in global_transcript_reasons:
                        continue
                    prefixed = f"{kpi.kpi_name}: {r}"
                    if prefixed not in all_review_reasons:
                        all_review_reasons.append(prefixed)

        # =========================================================================
        # 3. OVERALL MANUAL REVIEW DETERMINATION
        # =========================================================================
        overall_review_required = (
            any(kpi.manual_review_required for kpi in updated_kpis)
            or global_review_mandatory
            or initial_review_required
        )

        # Deduplicate overall review reasons
        seen_overall: Set[str] = set()
        deduped_overall_reasons: List[str] = []
        for r in all_review_reasons:
            if r not in seen_overall:
                seen_overall.add(r)
                deduped_overall_reasons.append(r)

        return QualityGateResult(
            kpi_results=updated_kpis,
            manual_review_required=overall_review_required,
            review_reasons=deduped_overall_reasons,
            evidence_integrity_issues=integrity_issues,
            triggered_rules=triggered_rules,
        )
