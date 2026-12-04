"""Read-only call assessment derived from the final M5 findings."""
from collections import Counter

from app.kpi_validation.kpi_rules import ACTIVE_KPI_NAMES
from app.kpi_validation.schema import M5ValidationResult


def workflow_review(job, result):
    """Older jobs saved the combined workflow and M5 review flag."""
    if result is None:
        return job.get("review", False)
    return job.get("upstream_review", job.get("review", False) and not result.manual_review_required)


def assess(result: M5ValidationResult | None, *, upstream_review=False, complete=True, job=None):
    if job is not None:
        upstream_review = upstream_review or workflow_review(job, result)
        complete = complete and job.get("status") == "Complete"
    items = result.kpi_results if result else []
    findings = [(item.kpi_name, item.verdict) for item in items]
    if not result and job:
        findings = [(item.get("name"), item.get("verdict")) for item in (job.get("results") or [])
                    if isinstance(item, dict)]
    counts = Counter(verdict for _, verdict in findings)
    confirmed = counts["CONFIRMED_VIOLATION"]
    insufficient = counts["INSUFFICIENT_EVIDENCE"]
    reasons = []
    if result:
        reasons.extend(result.review_reasons)
        reasons.extend(result.evidence_integrity_issues)
        reasons.extend(result.input_quality.transcript_quality_flags)
        quality = result.input_quality
        if (quality.total_segments and quality.overlapping_segment_count / quality.total_segments > 0.4
                and not any("HIGH_OVERLAP" in flag for flag in quality.transcript_quality_flags)):
            reasons.append("High transcript overlap requires review.")
        for item in items:
            if item.review_reason:
                reasons.extend(item.review_reason.split("; "))
            for evidence in [*item.evidence, *item.counter_evidence]:
                reasons.extend(evidence.evidence_integrity_flags)
                if evidence.quote_verification_status in {"UNVERIFIED", "INVALID_SEGMENT_ID"}:
                    reasons.append(f"{item.kpi_name}: segment {evidence.segment_id} has {evidence.quote_verification_status} evidence.")
                if evidence.has_timestamp_mismatch or evidence.has_speaker_id_mismatch or evidence.has_speaker_role_mismatch:
                    reasons.append(f"{item.kpi_name}: source metadata mismatch on segment {evidence.segment_id}.")
    if upstream_review:
        reasons.append("Audit workflow requires review.")
    expected = set(ACTIVE_KPI_NAMES)
    names = [name for name, _ in findings]
    legacy = result.prompt_version.split(".")[0] in {"1", "2"} if result else "insurance_misselling" in names
    if legacy:
        expected = {"brokerage_reduction", "unauthorized_access", "insurance_misselling"}
    if result:
        successful = (result.processing_metadata.request_status == "SUCCESS"
                      and "request_status" in result.processing_metadata.model_fields_set
                      and "manual_review_required" in result.model_fields_set)
    else:
        # Completed dashboard jobs persist final verdicts and the combined review flag
        # only after successful M5 validation. Older workbook rows lack this detail.
        successful = job and job.get("status") == "Complete" and isinstance(job.get("review"), bool)
    known_verdicts = {"COMPLIANT", "CONFIRMED_VIOLATION", "INSUFFICIENT_EVIDENCE", "NOT_APPLICABLE", "FALSE_POSITIVE"}
    complete = (complete and successful and set(names) == expected and len(names) == len(expected)
                and set(counts) <= known_verdicts)
    if not complete:
        reasons.append("Complete validated KPI assessment unavailable.")
    review = bool(reasons or insufficient or (result and result.manual_review_required)
                  or any(item.manual_review_required for item in items))
    if not complete:
        status = "INCOMPLETE"
    elif confirmed and insufficient:
        status = "CONFIRMED_AND_UNRESOLVED"
    elif confirmed:
        status = "CONFIRMED_VIOLATION"
    elif insufficient:
        status = "UNRESOLVED"
    elif review:
        status = "REVIEW_REQUIRED"
    elif counts["NOT_APPLICABLE"] == len(names):
        status = "NO_APPLICABLE_KPIS"
    elif counts["COMPLIANT"] == len(names):
        status = "ALL_COMPLIANT"
    else:
        status = "NO_CONFIRMED_FINDINGS"
    title = status.replace("_", " ")
    if status == "CONFIRMED_AND_UNRESOLVED":
        title = "CONFIRMED VIOLATION + UNRESOLVED"
    parts = [title]
    if confirmed or insufficient:
        parts.append(f"{confirmed} confirmed")
    if insufficient:
        parts.append(f"{insufficient} insufficient")
    if review and status != "REVIEW_REQUIRED":
        parts.append("review required")
    return {
        "assessment_status": status, "assessment_summary": " — ".join(parts),
        "confirmed_violation_count": confirmed, "insufficient_evidence_count": insufficient,
        "compliant_count": counts["COMPLIANT"], "not_applicable_count": counts["NOT_APPLICABLE"],
        "false_positive_count": counts["FALSE_POSITIVE"], "applicable_kpi_count": len(names) - counts["NOT_APPLICABLE"],
        "manual_review_required": review, "review_reasons": list(dict.fromkeys(filter(None, reasons))),
        "has_violations": bool(confirmed),
    }
