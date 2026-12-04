"""
Validation and Safeguards Module for M4.5 Speaker Role Classification.

Enforces strict compliance rules, anti-hallucination checks, confidence
calibration, and automatic manual review flagging.

Safeguards:
1. Validates allowed roles: strictly 'RM', 'CUSTOMER', 'UNKNOWN'.
2. Checks role conflict: prevents both speakers being labeled RM or both CUSTOMER.
3. Checks multi-speaker calls (> 2 speakers).
4. Flags low turn count: speakers with < 3 turns flagged for manual review.
5. Flags heavy overlap contamination: speakers with > 50% overlapping turns.
6. Calibrates confidence: missing evidence or UNKNOWN forces LOW confidence and manual review.
7. Graceful fallback on malformed or incomplete LLM responses.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from app.classification.role_schema import (
    ConfidenceType,
    RoleType,
    SpeakerRoleClassification,
)
from app.diarization.speaker_wise_schema import SpeakerWiseDiarizedTranscript

logger = logging.getLogger("call_audit.classification.role_validator")


def validate_and_calibrate_speaker_role(
    classification_data: Dict[str, Any],
    speaker_id: str,
    total_turns: int,
    overlap_turns: int,
) -> SpeakerRoleClassification:
    """
    Validate and calibrate a single speaker's role classification.
    """
    raw_role = classification_data.get("role", "UNKNOWN")
    raw_confidence = classification_data.get("confidence_level", "LOW")
    evidence = classification_data.get("evidence", [])
    reasoning = classification_data.get("reasoning", "No reasoning provided.")
    requires_review = bool(classification_data.get("requires_manual_review", False))
    review_reasons: List[str] = []

    if classification_data.get("review_reason"):
        review_reasons.append(str(classification_data["review_reason"]))

    # Normalize role
    role_str = str(raw_role).strip().upper()
    if role_str in {"RM", "RELATIONSHIP_MANAGER", "EXECUTIVE", "AGENT"}:
        role: RoleType = "RM"
    elif role_str in {"CUSTOMER", "CLIENT", "CALLER"}:
        role: RoleType = "CUSTOMER"
    else:
        role = "UNKNOWN"

    # Normalize confidence
    conf_str = str(raw_confidence).strip().upper()
    if conf_str in {"HIGH", "MEDIUM", "LOW"}:
        confidence: ConfidenceType = conf_str  # type: ignore
    else:
        confidence = "LOW"

    # Ensure evidence is a list of strings
    if not isinstance(evidence, list):
        evidence = [str(evidence)] if evidence else []
    evidence = [str(e).strip() for e in evidence if str(e).strip()]

    # Safeguard 1: Insufficient justification forces UNKNOWN
    # Evidence verbatim quotations are no longer required from the LLM; reasoning provides justification.
    has_justification = bool(evidence) or (
        bool(reasoning)
        and reasoning.strip() != ""
        and reasoning.strip().lower() != "no reasoning provided."
    )
    if role != "UNKNOWN" and not has_justification:
        logger.warning(
            "Speaker %s assigned %s without reasoning or evidence. Downgrading to UNKNOWN.",
            speaker_id,
            role,
        )
        role = "UNKNOWN"
        confidence = "LOW"
        requires_review = True
        review_reasons.append(f"Speaker {speaker_id} classified without supporting evidence or reasoning.")

    # Safeguard 2: Low turn count (< 3 turns)
    if total_turns < 3:
        requires_review = True
        review_reasons.append(f"Speaker {speaker_id} has very few turns ({total_turns} turns).")
        if confidence == "HIGH":
            confidence = "MEDIUM"

    # Safeguard 3: Heavy overlap contamination (> 50% turns overlapping)
    if total_turns > 0 and (overlap_turns / total_turns) > 0.5:
        requires_review = True
        overlap_pct = (overlap_turns / total_turns) * 100.0
        review_reasons.append(
            f"Speaker {speaker_id} turns heavily overlap with concurrent speech ({overlap_pct:.1f}% overlapping)."
        )
        if confidence == "HIGH":
            confidence = "MEDIUM"

    # Safeguard 4: UNKNOWN role always requires manual review and LOW confidence
    if role == "UNKNOWN":
        confidence = "LOW"
        requires_review = True
        if not review_reasons:
            review_reasons.append(f"Speaker {speaker_id} role could not be determined with certainty.")

    combined_review_reason = "; ".join(review_reasons) if review_reasons else None

    return SpeakerRoleClassification(
        speaker_id=speaker_id,
        role=role,
        evidence=evidence,
        reasoning=reasoning,
        confidence_level=confidence,
        requires_manual_review=requires_review,
        review_reason=combined_review_reason,
    )


def validate_classification(
    raw_response: Dict[str, Any],
    transcript: SpeakerWiseDiarizedTranscript,
) -> Tuple[List[SpeakerRoleClassification], str, bool, List[str]]:
    """
    Validate full LLM classification output against transcript metadata and domain constraints.

    Returns:
    - speaker_roles: List of calibrated SpeakerRoleClassification objects
    - summary: Overall classification summary
    - requires_manual_review: Global flag indicating if recording needs auditor review
    - review_reasons: List of reasons flagging manual review
    """
    expected_speakers = transcript.speaker_ids
    raw_speaker_roles = raw_response.get("speaker_roles", [])
    raw_summary = raw_response.get("classification_summary", "")

    # Index raw LLM results by speaker_id
    raw_by_speaker: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_speaker_roles, list):
        for item in raw_speaker_roles:
            if isinstance(item, dict) and "speaker_id" in item:
                raw_by_speaker[item["speaker_id"]] = item

    # Calculate per-speaker turn and overlap counts from transcript
    turn_counts: Dict[str, int] = {spk: 0 for spk in expected_speakers}
    overlap_counts: Dict[str, int] = {spk: 0 for spk in expected_speakers}

    for seg in transcript.segments:
        segment_speakers = seg.speaker_ids or [seg.speaker_id]
        for speaker_id in segment_speakers:
            if speaker_id in turn_counts:
                turn_counts[speaker_id] += 1
                if seg.is_overlapping:
                    overlap_counts[speaker_id] += 1

    validated_roles: List[SpeakerRoleClassification] = []
    global_review_reasons: List[str] = []

    # Calibrate each expected speaker
    for spk_id in expected_speakers:
        spk_data = raw_by_speaker.get(spk_id, {
            "speaker_id": spk_id,
            "role": "UNKNOWN",
            "evidence": [],
            "reasoning": "Speaker omitted by classification model.",
            "confidence_level": "LOW",
            "requires_manual_review": True,
            "review_reason": "Speaker omitted from LLM response.",
        })

        calibrated = validate_and_calibrate_speaker_role(
            classification_data=spk_data,
            speaker_id=spk_id,
            total_turns=turn_counts.get(spk_id, 0),
            overlap_turns=overlap_counts.get(spk_id, 0),
        )
        validated_roles.append(calibrated)
        if calibrated.requires_manual_review and calibrated.review_reason:
            global_review_reasons.append(calibrated.review_reason)

    # Global Safeguard 1: Multi-speaker (> 2 speakers)
    if len(expected_speakers) > 2:
        global_review_reasons.append(
            f"Unusual multi-party conversation detected ({len(expected_speakers)} speakers)."
        )

    # Global Safeguard 2: Role Conflict (e.g. multiple RMs or multiple CUSTOMERs)
    rm_count = sum(1 for r in validated_roles if r.role == "RM")
    customer_count = sum(1 for r in validated_roles if r.role == "CUSTOMER")
    unknown_count = sum(1 for r in validated_roles if r.role == "UNKNOWN")

    if rm_count > 1:
        global_review_reasons.append(
            f"Conflicting roles detected: {rm_count} speakers assigned RM."
        )
    if customer_count > 1 and rm_count == 0:
        global_review_reasons.append(
            f"Conflicting roles detected: {customer_count} speakers assigned CUSTOMER with no RM."
        )
    if unknown_count == len(expected_speakers):
        global_review_reasons.append(
            "All speakers classified as UNKNOWN."
        )

    requires_manual_review = len(global_review_reasons) > 0

    if not raw_summary:
        raw_summary = (
            f"Classified {len(validated_roles)} speakers: "
            f"{rm_count} RM, {customer_count} CUSTOMER, {unknown_count} UNKNOWN."
        )

    return validated_roles, raw_summary, requires_manual_review, global_review_reasons


def create_fallback_classification(
    transcript: SpeakerWiseDiarizedTranscript,
    fallback_reason: str,
) -> Tuple[List[SpeakerRoleClassification], str, bool, List[str]]:
    """
    Generate conservative fallback output when LLM response is malformed or API fails.
    Assigns UNKNOWN to all speakers and flags for manual review.
    """
    logger.warning("Generating fallback UNKNOWN classification: %s", fallback_reason)
    speaker_roles: List[SpeakerRoleClassification] = []

    for spk_id in transcript.speaker_ids:
        speaker_roles.append(
            SpeakerRoleClassification(
                speaker_id=spk_id,
                role="UNKNOWN",
                evidence=[],
                reasoning=f"Automated fallback triggered: {fallback_reason}",
                confidence_level="LOW",
                requires_manual_review=True,
                review_reason=fallback_reason,
            )
        )

    summary = f"Classification fallback applied due to error: {fallback_reason}"
    review_reasons = [f"Classification failed: {fallback_reason}"]
    return speaker_roles, summary, True, review_reasons
