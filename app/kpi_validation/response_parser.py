"""
Response Parser and Evidence Verification Module for M5 KPI Validation.

Phase H1 – Evidence quote verification, mismatch tracking, and 5-state verdict taxonomy.

Validates model output against strict schema requirements and cross-references
cited evidence against true transcript speech turns:
- Validates presence of all active KPIs.
- Verifies cited segment IDs against real transcript data.
- Performs quote verification: exact, normalized, and partial substring matching.
- Preserves model-generated quotes and source transcript text separately.
- Detects and records speaker ID, role, and timestamp mismatches.
- Flags evidence integrity failures for manual review.
- Enforces verdict taxonomy rules (FALSE_POSITIVE only with allegation).
- Normalizes confidence scores and verdicts.
- Synthesizes recording-level aggregate violation and review metrics.
"""

import logging
import math
from collections import Counter
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from app.kpi_validation.kpi_rules import ACTIVE_KPI_NAMES
from app.kpi_validation.quality_gate import QualityGate
from app.kpi_validation.schema import (
    EvidenceVerificationStatus,
    KPIEvidenceItem,
    KPIValidationResultItem,
    KPIVerdictType,
    TranscriptQualitySummary,
)
from app.kpi_validation.transcript_loader import StandardizedTranscript
from app.kpi_validation.transcript_preprocessor import TranscriptPreprocessor

logger = logging.getLogger("call_audit.kpi_validation.response_parser")

EXPECTED_KPIS = ACTIVE_KPI_NAMES

# Timestamp tolerance for mismatch detection (seconds)
TIMESTAMP_TOLERANCE = 1.0

# Preserve punctuation within financial tokens. Sentence-ending delimiters can
# bound an excerpt. NFC is applied per token so offsets still index source text.
_TOKEN = re.compile(r'(?:[^\s\u0964\u0965!?.,]|[.,](?!\s|$))+|[\u0964\u0965!?.,]')


def _normalize_text_for_comparison(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def _tokens(text):
    return [(unicodedata.normalize("NFC", m[0]), m.start(), m.end())
            for m in _TOKEN.finditer(text)]


def _matches(quote, source):
    """Return original half-open character offsets for contiguous matches."""
    if not isinstance(quote, str) or not quote.strip() or not source:
        return []
    target = _tokens(quote)
    tokens = _tokens(source)
    size = len(target)
    normalized = " ".join(unicodedata.normalize("NFC", quote).split())
    matches = []
    for i in range(len(tokens) - size + 1):
        if tokens[i][0] != target[0][0]:
            continue
        start, end = tokens[i][1], tokens[i + size - 1][2]
        if " ".join(unicodedata.normalize("NFC", source[start:end]).split()) == normalized:
            matches.append((start, end))
    return matches


def _verification(quote, source, matches):
    if len(matches) != 1:
        return "UNVERIFIED", "none"
    start, end = matches[0]
    if source[:start].strip() or source[end:].strip():
        return "VERIFIED_PARTIAL", "partial_substring"
    if quote == source:
        return "VERIFIED_EXACT", "exact"
    return "VERIFIED_NORMALIZED", "normalized"


def verify_quote(model_quote: str, source_text: str) -> Tuple[EvidenceVerificationStatus, str]:
    return _verification(model_quote, source_text, _matches(model_quote, source_text))


def _valid_interval(turn, duration):
    start, end = turn.start, turn.end
    if turn.raw_data:
        # The standardized loader has display defaults for missing fields.
        start, end = turn.raw_data.get("start"), turn.raw_data.get("end")
    return (type(start) in (int, float) and type(end) in (int, float)
            and math.isfinite(start) and math.isfinite(end)
            and 0 <= start < end <= duration)


def _build_evidence_item(
    ev: Dict[str, Any],
    real_turn: Any,
    transcript: StandardizedTranscript,
    expected_kpi: str,
    item_review_reasons: List[str],
    evidence_integrity_flags: List[str],
) -> Tuple[KPIEvidenceItem, bool]:
    """
    Build a verified evidence item from model output and source transcript turn.

    Returns:
        (evidence_item, needs_review)
    """
    needs_review = False

    model_speaker_id = str(ev.get("speaker_id", ""))
    model_speaker_role = str(ev.get("speaker_role", ""))
    model_start = ev.get("start_time")
    model_end = ev.get("end_time")
    model_quote = ev.get("exact_quote") if isinstance(ev.get("exact_quote"), str) else None
    ev_exp = str(ev.get("evidence_explanation", "")).strip()

    seg_id = real_turn.segment_id
    source_text = real_turn.text
    source_speaker_id = real_turn.speaker_id
    source_speaker_role = real_turn.speaker_role
    source_start = real_turn.start
    source_end = real_turn.end

    # Quote verification
    matches = _matches(model_quote, source_text)
    verification_status, match_method = _verification(model_quote, source_text, matches)
    per_item_flags: List[str] = []

    if not _valid_interval(real_turn, transcript.duration) or real_turn.status != "SUCCESS":
        verification_status, match_method = "UNVERIFIED", "none"
        per_item_flags.append("Invalid source interval or unsuccessful cited turn.")
    overlap_ids = set(real_turn.overlap_with_segments)
    overlap_ids.update(t.segment_id for t in transcript.segments
                       if t is not real_turn and t.segment_id is not None
                       and t.start < source_end and source_start < t.end)
    if real_turn.is_overlapping or overlap_ids:
        per_item_flags.append(f"Cited source turn overlaps another turn. Partner IDs: {sorted(overlap_ids)}.")
    if verification_status != "UNVERIFIED":
        for other in transcript.segments:
            if other is not real_turn and _matches(model_quote, other.text):
                per_item_flags.append("Quote also occurs in another source turn.")
                break
        if any(t.status != "SUCCESS" or not t.text.strip() or t.segment_id is None
               for t in transcript.segments):
            per_item_flags.append("Incomplete source transcript. Review quote attribution.")
    item_review_reasons.extend(per_item_flags)
    needs_review = bool(per_item_flags)
    if verification_status == "UNVERIFIED":
        msg = f"Quote verification FAILED for segment #{seg_id}: model quote does not match source text."
        item_review_reasons.append(msg)
        evidence_integrity_flags.append(f"{expected_kpi}: {msg}")
        per_item_flags.append(msg)
        needs_review = True

    # Speaker ID mismatch
    has_speaker_id_mismatch = False
    if model_speaker_id and model_speaker_id != source_speaker_id:
        has_speaker_id_mismatch = True
        msg = f"Speaker ID mismatch on segment #{seg_id}: model={model_speaker_id}, source={source_speaker_id}."
        item_review_reasons.append(msg)
        per_item_flags.append(msg)
        needs_review = True

    # Speaker role mismatch
    has_speaker_role_mismatch = False
    if model_speaker_role and model_speaker_role.upper() != source_speaker_role.upper():
        has_speaker_role_mismatch = True
        msg = f"Speaker role mismatch on segment #{seg_id}: model={model_speaker_role}, source={source_speaker_role}."
        item_review_reasons.append(msg)
        per_item_flags.append(msg)
        needs_review = True

    # Timestamp mismatch
    has_timestamp_mismatch = False
    model_start_f = None
    model_end_f = None
    if model_start is not None:
        try:
            model_start_f = float(model_start)
        except (ValueError, TypeError):
            has_timestamp_mismatch = True
    if model_end is not None:
        try:
            model_end_f = float(model_end)
        except (ValueError, TypeError):
            has_timestamp_mismatch = True

    if model_start_f is not None and (not math.isfinite(model_start_f) or abs(model_start_f - source_start) > TIMESTAMP_TOLERANCE):
        has_timestamp_mismatch = True
    if model_end_f is not None and (not math.isfinite(model_end_f) or abs(model_end_f - source_end) > TIMESTAMP_TOLERANCE):
        has_timestamp_mismatch = True

    if has_timestamp_mismatch:
        msg = (
            f"Timestamp mismatch on segment #{seg_id}: "
            f"model=[{model_start_f}->{model_end_f}], source=[{source_start}->{source_end}]."
        )
        item_review_reasons.append(msg)
        per_item_flags.append(msg)

    # Build evidence item using SOURCE values as authoritative,
    # preserving model values for auditing
    evidence = KPIEvidenceItem(
        segment_id=seg_id,
        # Authoritative values from source
        speaker_id=source_speaker_id,
        speaker_role=source_speaker_role,
        binding_version="1.0",
        model_segment_id=ev.get("segment_id"),
        resolved_source_segment_id=seg_id,
        verified_source_quote=source_text[matches[0][0]:matches[0][1]] if verification_status != "UNVERIFIED" else None,
        overlapping_source_segment_ids=sorted(overlap_ids),
        source_start_offset=matches[0][0] if len(matches) == 1 else None,
        source_end_offset=matches[0][1] if len(matches) == 1 else None,
        timing_scope="SOURCE_TURN" if verification_status != "UNVERIFIED" else "UNAVAILABLE",
        start_time=source_start if verification_status != "UNVERIFIED" else None,
        end_time=source_end if verification_status != "UNVERIFIED" else None,
        # Model-generated quote preserved; source text stored separately
        exact_quote=model_quote or "",
        evidence_explanation=ev_exp,
        # H1 verification metadata
        quote_verification_status=verification_status,
        source_transcript_text=source_text,
        model_generated_quote=model_quote,
        quote_match_method=match_method,
        # Mismatch tracking
        source_speaker_id=source_speaker_id if has_speaker_id_mismatch else None,
        source_speaker_role=source_speaker_role if has_speaker_role_mismatch else None,
        source_start_time=source_start,
        source_end_time=source_end,
        has_speaker_id_mismatch=has_speaker_id_mismatch,
        has_speaker_role_mismatch=has_speaker_role_mismatch,
        has_timestamp_mismatch=has_timestamp_mismatch,
        evidence_integrity_flags=per_item_flags,
    )

    return evidence, needs_review


def _build_fabricated_evidence_item(
    seg_id_int: Optional[int],
    ev: Dict[str, Any],
    expected_kpi: str,
    item_review_reasons: List[str],
    evidence_integrity_flags: List[str],
) -> KPIEvidenceItem:
    """Build an evidence item for a fabricated/non-existent segment ID."""
    model_quote = ev.get("exact_quote") if isinstance(ev.get("exact_quote"), str) else None
    msg = f"Evidence cites missing, malformed, duplicate or fabricated segment_id {ev.get('segment_id')!r}."
    logger.warning("KPI '%s': %s", expected_kpi, msg)
    item_review_reasons.append(msg)
    evidence_integrity_flags.append(f"{expected_kpi}: {msg}")

    return KPIEvidenceItem(
        segment_id=seg_id_int,
        speaker_id=str(ev.get("speaker_id", "UNKNOWN")),
        speaker_role=str(ev.get("speaker_role", "UNKNOWN")),
        binding_version="1.0",
        model_segment_id=ev.get("segment_id"),
        timing_scope="UNAVAILABLE",
        exact_quote=model_quote or "",
        evidence_explanation=str(ev.get("evidence_explanation", "")),
        quote_verification_status="INVALID_SEGMENT_ID",
        source_transcript_text=None,
        model_generated_quote=model_quote,
        quote_match_method="none",
        evidence_integrity_flags=[f"[FABRICATED SEGMENT #{seg_id_int}] {msg}"],
    )


def _process_evidence_list(
    raw_evidence_list: Any,
    real_turns_by_id: Dict[int, Any],
    transcript: StandardizedTranscript,
    expected_kpi: str,
    item_review_reasons: List[str],
    evidence_integrity_flags: List[str],
) -> Tuple[List[KPIEvidenceItem], bool]:
    """Process and verify a list of evidence items from model output."""
    verified_evidence: List[KPIEvidenceItem] = []
    needs_review = False

    if not isinstance(raw_evidence_list, list):
        item_review_reasons.append("Malformed evidence list requires review.")
        return verified_evidence, True

    for ev_idx, ev in enumerate(raw_evidence_list):
        if not isinstance(ev, dict):
            item_review_reasons.append("Malformed evidence item requires review.")
            needs_review = True
            continue

        seg_id = ev.get("segment_id")
        seg_id_int = seg_id if type(seg_id) is int and seg_id >= 0 else None
        real_turn = real_turns_by_id.get(seg_id_int)
        if not real_turn:
            evidence = _build_fabricated_evidence_item(
                seg_id_int, ev, expected_kpi, item_review_reasons, evidence_integrity_flags
            )
            verified_evidence.append(evidence)
            needs_review = True
            continue

        evidence, ev_needs_review = _build_evidence_item(
            ev, real_turn, transcript, expected_kpi, item_review_reasons, evidence_integrity_flags
        )
        verified_evidence.append(evidence)
        if ev_needs_review:
            needs_review = True

    return verified_evidence, needs_review


def _evidence_quality(evidence, counter_evidence):
    """Describe the submitted evidence set without asserting recall or completeness."""
    all_items = evidence + counter_evidence
    return {
        "support_count": len(evidence),
        "counter_evidence_count": len(counter_evidence),
        "distinct_support_source_ids": list(dict.fromkeys(
            e.resolved_source_segment_id for e in evidence
            if e.resolved_source_segment_id is not None)),
        "verified_support_count": sum(e.quote_verification_status.startswith("VERIFIED_") for e in evidence),
        "unverified_count": sum(not e.quote_verification_status.startswith("VERIFIED_") for e in all_items),
        "overlap_count": sum(bool(e.overlapping_source_segment_ids) or
                             any("overlaps another turn" in r for r in e.evidence_integrity_flags)
                             for e in all_items),
        "integrity_issues": list(dict.fromkeys(r for e in all_items for r in e.evidence_integrity_flags)),
        "missing_support": not evidence,
        "missing_counter_evidence": not counter_evidence,
        "completeness_assessed": False,
        "human_reviewed": False,
    }


def parse_and_verify_response(
    raw_json: Optional[Dict[str, Any]],
    transcript: StandardizedTranscript,
    has_allegation: bool = False,
    quality_summary: Optional[TranscriptQualitySummary] = None,
    preserve_model_verdict: bool = False,
) -> Tuple[List[KPIValidationResultItem], str, bool, Dict[str, int], bool, List[str], List[str]]:
    """
    Parse LLM response dict, cross-verify all evidence with ground-truth turns, and build validated results.

    Args:
        raw_json: Parsed JSON dict from LLM output.
        transcript: Source transcript for evidence verification.
        has_allegation: Whether an external allegation context was provided.
        quality_summary: Optional precomputed TranscriptQualitySummary.

    Returns:
        Tuple containing:
        - kpi_results: List[KPIValidationResultItem]
        - overall_summary: str
        - has_violations: bool
        - verdict_counts: Dict[str, int] with keys for each verdict type
        - manual_review_required: bool
        - review_reasons: List[str]
        - evidence_integrity_issues: List[str]
    """
    # Index real turns by segment_id
    id_counts = Counter(t.segment_id for t in transcript.segments)
    real_turns_by_id = {t.segment_id: t for t in transcript.segments
                        if type(t.segment_id) is int and t.segment_id >= 0
                        and id_counts[t.segment_id] == 1}

    kpi_results: List[KPIValidationResultItem] = []
    global_review_reasons: List[str] = []
    all_evidence_integrity_issues: List[str] = []

    if not raw_json or not isinstance(raw_json, dict):
        logger.error("LLM returned empty or non-dict JSON. Generating fallback results.")
        err_reason = "Model output failed JSON parsing or was empty."
        global_review_reasons.append(err_reason)
        for kpi_name in EXPECTED_KPIS:
            kpi_results.append(
                KPIValidationResultItem(
                    kpi_name=kpi_name,
                    verdict="INSUFFICIENT_EVIDENCE",
                    confidence=0.0,
                    explanation=f"Validation failed: {err_reason}",
                    evidence=[],
                    counter_evidence=[],
                    manual_review_required=True,
                    review_reason=err_reason,
                )
            )
        verdict_counts = {
            "CONFIRMED_VIOLATION": 0,
            "COMPLIANT": 0,
            "NOT_APPLICABLE": 0,
            "FALSE_POSITIVE": 0,
            "INSUFFICIENT_EVIDENCE": len(kpi_results),
        }
        return (
            kpi_results,
            f"Validation fallback applied: {err_reason}",
            False,
            verdict_counts,
            True,
            global_review_reasons,
            all_evidence_integrity_issues,
        )

    overall_summary = str(raw_json.get("overall_summary", "")).strip()

    # Index model's KPI results by kpi_name
    raw_kpi_list = raw_json.get("kpi_results", [])
    raw_kpis_by_name: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_kpi_list, list):
        for item in raw_kpi_list:
            if isinstance(item, dict) and "kpi_name" in item:
                norm_name = str(item["kpi_name"]).strip().lower()
                raw_kpis_by_name[norm_name] = item

    for expected_kpi in EXPECTED_KPIS:
        raw_item = raw_kpis_by_name.get(expected_kpi)

        if not raw_item:
            reason = f"Model response omitted evaluation for KPI '{expected_kpi}'."
            global_review_reasons.append(reason)
            kpi_results.append(
                KPIValidationResultItem(
                    kpi_name=expected_kpi,
                    verdict="INSUFFICIENT_EVIDENCE",
                    confidence=0.0,
                    explanation="KPI evaluation omitted in LLM response.",
                    evidence=[],
                    counter_evidence=[],
                    manual_review_required=True,
                    review_reason=reason,
                )
            )
            continue

        raw_verdict = raw_item.get("verdict", "INSUFFICIENT_EVIDENCE")
        raw_conf = raw_item.get("confidence", 0.5)
        explanation = str(raw_item.get("explanation", "No explanation provided.")).strip()
        needs_review = bool(raw_item.get("manual_review_required", False))
        review_reason = raw_item.get("review_reason")

        item_review_reasons: List[str] = []
        item_evidence_integrity: List[str] = []
        if review_reason:
            item_review_reasons.append(str(review_reason))

        # Parse & verify evidence items
        raw_evidence_list = raw_item.get("evidence", [])
        verified_evidence, ev_needs_review = _process_evidence_list(
            raw_evidence_list, real_turns_by_id, transcript, expected_kpi,
            item_review_reasons, item_evidence_integrity,
        )
        if ev_needs_review:
            needs_review = True

        # Parse & verify counter_evidence items
        raw_counter_evidence = raw_item.get("counter_evidence", [])
        verified_counter_evidence, ce_needs_review = _process_evidence_list(
            raw_counter_evidence, real_turns_by_id, transcript, expected_kpi,
            item_review_reasons, item_evidence_integrity,
        )
        if ce_needs_review:
            needs_review = True

        # Normalize verdict using Pydantic validator
        # Create a temporary item to trigger the validator
        norm_verdict: KPIVerdictType = KPIValidationResultItem(
            kpi_name=expected_kpi,
            verdict=raw_verdict,
            confidence=0.5,
            explanation="temp",
        ).verdict

        # H1: FALSE_POSITIVE without allegation correction
        if norm_verdict == "FALSE_POSITIVE" and not has_allegation:
            msg = (
                f"KPI '{expected_kpi}': Model returned FALSE_POSITIVE without an external allegation. "
                + ("Flagging for review." if preserve_model_verdict else "Reclassifying to COMPLIANT.")
            )
            logger.warning(msg)
            item_review_reasons.append(msg)
            if not preserve_model_verdict:
                norm_verdict = "COMPLIANT"
            needs_review = True

        # Safeguard: CONFIRMED_VIOLATION requires supporting evidence
        if norm_verdict == "CONFIRMED_VIOLATION" and len(verified_evidence) == 0:
            msg = f"KPI '{expected_kpi}' marked as CONFIRMED_VIOLATION without any evidence citations."
            logger.warning(msg)
            item_review_reasons.append(msg)
            if not preserve_model_verdict:
                norm_verdict = "INSUFFICIENT_EVIDENCE"
            needs_review = True

        # Safeguard: CONFIRMED_VIOLATION with only UNVERIFIED/INVALID quotes
        if norm_verdict == "CONFIRMED_VIOLATION" and verified_evidence:
            has_any_verified = any(
                e.quote_verification_status in ("VERIFIED_EXACT", "VERIFIED_NORMALIZED", "VERIFIED_PARTIAL")
                for e in verified_evidence
            )
            if not has_any_verified:
                msg = (
                    f"KPI '{expected_kpi}': CONFIRMED_VIOLATION has evidence but all quotes failed verification. "
                    + ("Flagging for review." if preserve_model_verdict else "Downgrading to INSUFFICIENT_EVIDENCE.")
                )
                logger.warning(msg)
                item_review_reasons.append(msg)
                item_evidence_integrity.append(msg)
                if not preserve_model_verdict:
                    norm_verdict = "INSUFFICIENT_EVIDENCE"
                needs_review = True

        combined_item_review = "; ".join(item_review_reasons) if item_review_reasons else None
        if combined_item_review:
            global_review_reasons.append(f"{expected_kpi}: {combined_item_review}")
            needs_review = True

        all_evidence_integrity_issues.extend(item_evidence_integrity)

        kpi_item = KPIValidationResultItem(
            processing_status="PROCESSING_FAILED" if raw_item.get("processing_status") == "PROCESSING_FAILED" else "COMPLETED",
            kpi_name=expected_kpi,
            original_model_verdict=None if "extracted_events" in raw_item else raw_item.get("verdict"),
            extracted_events=raw_item.get("extracted_events"),
            evidence_quality=_evidence_quality(verified_evidence, verified_counter_evidence),
            verdict=norm_verdict,
            confidence=raw_conf,
            explanation=explanation,
            evidence=verified_evidence,
            counter_evidence=verified_counter_evidence,
            manual_review_required=needs_review,
            review_reason=combined_item_review,
        )
        kpi_results.append(kpi_item)

    # Phase H2: Apply deterministic quality gate
    effective_quality_summary = quality_summary
    if effective_quality_summary is None:
        effective_quality_summary = TranscriptPreprocessor.evaluate_quality(transcript)

    gate_result = QualityGate.evaluate(
        kpi_results=kpi_results,
        quality_summary=effective_quality_summary,
        transcript=transcript,
        initial_review_required=any(item.manual_review_required for item in kpi_results) or len(global_review_reasons) > 0,
        initial_review_reasons=global_review_reasons,
        evidence_integrity_issues=all_evidence_integrity_issues,
    )

    kpi_results = gate_result.kpi_results
    manual_review_required = gate_result.manual_review_required
    global_review_reasons = gate_result.review_reasons
    all_evidence_integrity_issues = gate_result.evidence_integrity_issues

    # Compute verdict counts (strictly preserved)
    verdict_counts = {
        "CONFIRMED_VIOLATION": sum(1 for item in kpi_results if item.verdict == "CONFIRMED_VIOLATION"),
        "COMPLIANT": sum(1 for item in kpi_results if item.verdict == "COMPLIANT"),
        "NOT_APPLICABLE": sum(1 for item in kpi_results if item.verdict == "NOT_APPLICABLE"),
        "FALSE_POSITIVE": sum(1 for item in kpi_results if item.verdict == "FALSE_POSITIVE"),
        "INSUFFICIENT_EVIDENCE": sum(1 for item in kpi_results if item.verdict == "INSUFFICIENT_EVIDENCE"),
    }

    has_violations = verdict_counts["CONFIRMED_VIOLATION"] > 0

    if not overall_summary:
        parts = []
        if verdict_counts["CONFIRMED_VIOLATION"]:
            parts.append(f"{verdict_counts['CONFIRMED_VIOLATION']} confirmed violation(s)")
        if verdict_counts["COMPLIANT"]:
            parts.append(f"{verdict_counts['COMPLIANT']} compliant")
        if verdict_counts["NOT_APPLICABLE"]:
            parts.append(f"{verdict_counts['NOT_APPLICABLE']} not applicable")
        if verdict_counts["FALSE_POSITIVE"]:
            parts.append(f"{verdict_counts['FALSE_POSITIVE']} false positive(s)")
        if verdict_counts["INSUFFICIENT_EVIDENCE"]:
            parts.append(f"{verdict_counts['INSUFFICIENT_EVIDENCE']} with insufficient evidence")
        overall_summary = f"Full conversation evaluation completed: {', '.join(parts)}."

    return (
        kpi_results,
        overall_summary,
        has_violations,
        verdict_counts,
        manual_review_required,
        global_review_reasons,
        all_evidence_integrity_issues,
    )
