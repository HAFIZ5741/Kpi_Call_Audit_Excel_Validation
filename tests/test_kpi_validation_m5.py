"""
Unit Tests for M5 KPI Compliance Validation – Phase H1.

Tests all 24 required cases for the 5-state verdict taxonomy,
evidence quote verification, mismatch tracking, and evidence integrity:

 1. CONFIRMED_VIOLATION verdict.
 2. COMPLIANT verdict.
 3. NOT_APPLICABLE verdict.
 4. FALSE_POSITIVE verdict (with allegation).
 5. INSUFFICIENT_EVIDENCE verdict.
 6. FALSE_POSITIVE without allegation must be reclassified.
 7. Existing allegation refuted by transcript.
 8. Valid segment ID with fabricated quote.
 9. Exact quote verification.
10. Normalized quote verification.
11. Quote mismatch.
12. Invalid segment ID.
13. Evidence verification status.
14. Model timestamp mismatch.
15. Model speaker ID mismatch.
16. Model role mismatch.
17. Original transcript metadata preserved.
18. Compliant counter-evidence.
19. NOT_APPLICABLE without fabricated evidence.
20. Manual review for evidence integrity failures.
21. Invalid JSON.
22. Missing KPI.
23. Existing output protection.
24. Atomic writing.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.kpi_validation.config import M5Config
from app.kpi_validation.llm_client import (
    ContextBudgetExceededError,
    LLMCompletionOutput,
    M5LLMConnectionError,
    M5LLMResponseError,
    M5QwenClient,
)
from app.kpi_validation.prompt_builder import (
    SYSTEM_PROMPT,
    build_full_conversation_user_prompt,
    format_transcript_lines,
)
from app.kpi_validation.response_parser import (
    parse_and_verify_response,
    verify_quote,
    _normalize_text_for_comparison,
)
from app.kpi_validation.schema import (
    KPIValidationResultItem,
    M5ValidationResult,
    ProcessingMetadata,
)
from app.kpi_validation.transcript_loader import (
    StandardizedTranscript,
    StandardizedTurn,
    TranscriptLoadError,
    load_transcript,
)
from app.kpi_validation.transcript_preprocessor import TranscriptPreprocessor
from app.kpi_validation.validator import (
    FullConversationKPIValidator,
    OutputCollisionError,
)


@pytest.fixture
def sample_turns() -> list:
    """Fixture providing standardized sample speech turns."""
    return [
        StandardizedTurn(
            segment_id=0,
            speaker_id="SPEAKER_00",
            speaker_role="RM",
            start=2.0,
            end=6.0,
            duration=4.0,
            text="Hello, Saurabh speaking from HDFC Securities.",
            is_overlapping=False,
        ),
        StandardizedTurn(
            segment_id=1,
            speaker_id="SPEAKER_01",
            speaker_role="CUSTOMER",
            start=6.5,
            end=9.0,
            duration=2.5,
            text="Yes, I want to discuss my mutual fund and brokerage rates.",
            is_overlapping=False,
        ),
        StandardizedTurn(
            segment_id=2,
            speaker_id="SPEAKER_00",
            speaker_role="RM",
            start=9.2,
            end=14.0,
            duration=4.8,
            text="Sure, our standard brokerage for equity delivery is 0.5 percent.",
            is_overlapping=True,
            overlap_with_segments=[3],
            overlap_duration_seconds=1.0,
        ),
        StandardizedTurn(
            segment_id=3,
            speaker_id="SPEAKER_01",
            speaker_role="CUSTOMER",
            start=13.0,
            end=15.0,
            duration=2.0,
            text="Okay, can you reduce it?",
            is_overlapping=True,
            overlap_with_segments=[2],
            overlap_duration_seconds=1.0,
        ),
        StandardizedTurn(
            segment_id=4,
            speaker_id="SPEAKER_00",
            speaker_role="RM",
            start=15.5,
            end=19.0,
            duration=3.5,
            text="No sir, brokerage rates are fixed by company policy.",
            is_overlapping=False,
        ),
    ]


@pytest.fixture
def sample_transcript(sample_turns, tmp_path) -> StandardizedTranscript:
    """Fixture providing a complete StandardizedTranscript."""
    return StandardizedTranscript(
        recording_id="TEST_REC_001",
        source_file="test_rec_001.wav",
        duration=20.0,
        num_speakers_detected=2,
        speaker_roles={"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"},
        segments=sample_turns,
        source_path=tmp_path / "test_rec_001.json",
    )


class TestH1VerdictTaxonomy:
    """Tests 1–7: 5-state verdict taxonomy and allegation handling."""

    def test_01_confirmed_violation(self, sample_transcript):
        """CONFIRMED_VIOLATION with valid evidence is accepted."""
        raw_json = {
            "overall_summary": "Brokerage violation detected.",
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "CONFIRMED_VIOLATION",
                    "confidence": 0.90,
                    "explanation": "RM offered brokerage reduction.",
                    "evidence": [
                        {
                            "segment_id": 2,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 9.2,
                            "end_time": 14.0,
                            "exact_quote": "our standard brokerage for equity delivery is 0.5 percent",
                            "evidence_explanation": "RM offered reduction.",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.9, "explanation": "Not discussed."},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.9, "explanation": "Not discussed."},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.9, "explanation": "Not discussed."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, summary, has_viol, counts, needs_rev, reasons, integrity = parse_and_verify_response(
            raw_json, sample_transcript, has_allegation=False
        )
        assert has_viol is True
        assert counts["CONFIRMED_VIOLATION"] == 1
        assert results[0].verdict == "CONFIRMED_VIOLATION"

    def test_02_compliant(self, sample_transcript):
        """COMPLIANT verdict accepted for independent scan."""
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "COMPLIANT", "confidence": 0.85, "explanation": "Brokerage discussed but RM refused reduction."},
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.90, "explanation": "No credentials solicited."},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.88, "explanation": "No issue."},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.88, "explanation": "No issue."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, counts, _, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=False)
        assert counts["COMPLIANT"] == 4
        assert all(r.verdict == "COMPLIANT" for r in results if r.kpi_name != "insider_trading")

    def test_03_not_applicable(self, sample_transcript):
        """NOT_APPLICABLE verdict accepted."""
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Brokerage not discussed."},
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No credential topic."},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Not discussed."},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Not discussed."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, counts, _, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=False)
        assert counts["NOT_APPLICABLE"] == 5
        assert all(r.verdict == "NOT_APPLICABLE" for r in results)

    def test_04_false_positive_with_allegation(self, sample_transcript):
        """FALSE_POSITIVE accepted when allegation is provided."""
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "FALSE_POSITIVE", "confidence": 0.90, "explanation": "Allegation refuted."},
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.90, "explanation": "No credential issue."},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.90, "explanation": "No issue."},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.90, "explanation": "No issue."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, counts, _, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=True)
        assert counts["FALSE_POSITIVE"] == 1
        assert results[0].verdict == "FALSE_POSITIVE"

    def test_05_insufficient_evidence(self, sample_transcript):
        """INSUFFICIENT_EVIDENCE verdict accepted."""
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "INSUFFICIENT_EVIDENCE", "confidence": 0.3, "explanation": "Audio unclear."},
                {"kpi_name": "unauthorized_access", "verdict": "INSUFFICIENT_EVIDENCE", "confidence": 0.3, "explanation": "Ambiguous."},
                {"kpi_name": "unauthorized_trading", "verdict": "INSUFFICIENT_EVIDENCE", "confidence": 0.3, "explanation": "Incomplete."},
                {"kpi_name": "financial_misconduct", "verdict": "INSUFFICIENT_EVIDENCE", "confidence": 0.3, "explanation": "Incomplete."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, counts, _, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=False)
        assert counts["INSUFFICIENT_EVIDENCE"] == 4

    def test_06_false_positive_without_allegation_reclassified(self, sample_transcript):
        """FALSE_POSITIVE without allegation must be reclassified to COMPLIANT."""
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "FALSE_POSITIVE", "confidence": 0.95, "explanation": "Compliant."},
                {"kpi_name": "unauthorized_access", "verdict": "FALSE_POSITIVE", "confidence": 0.95, "explanation": "No OTP."},
                {"kpi_name": "unauthorized_trading", "verdict": "FALSE_POSITIVE", "confidence": 0.95, "explanation": "No issue."},
                {"kpi_name": "financial_misconduct", "verdict": "FALSE_POSITIVE", "confidence": 0.95, "explanation": "No issue."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, counts, needs_rev, reasons, _ = parse_and_verify_response(
            raw_json, sample_transcript, has_allegation=False
        )
        # All should be reclassified to COMPLIANT
        assert counts["FALSE_POSITIVE"] == 0
        assert counts["COMPLIANT"] == 4
        assert all(r.verdict == "COMPLIANT" for r in results if r.kpi_name != "insider_trading")
        # Reclassification reasons logged
        assert any("FALSE_POSITIVE without an external allegation" in r for r in reasons)

    def test_07_allegation_refuted(self, sample_transcript):
        """Allegation context provided and refuted -> FALSE_POSITIVE accepted."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "FALSE_POSITIVE",
                    "confidence": 0.92,
                    "explanation": "Customer alleged brokerage reduction was offered, but transcript shows RM refused.",
                    "counter_evidence": [
                        {
                            "segment_id": 4,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 15.5,
                            "end_time": 19.0,
                            "exact_quote": "No sir, brokerage rates are fixed by company policy.",
                            "evidence_explanation": "RM explicitly refused brokerage reduction.",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Not discussed."},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Not discussed."},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Not discussed."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, counts, _, _, _ = parse_and_verify_response(
            raw_json, sample_transcript, has_allegation=True
        )
        assert results[0].verdict == "FALSE_POSITIVE"
        assert counts["FALSE_POSITIVE"] == 1
        assert len(results[0].counter_evidence) == 1
        assert results[0].counter_evidence[0].quote_verification_status in (
            "VERIFIED_EXACT", "VERIFIED_NORMALIZED", "VERIFIED_PARTIAL"
        )


class TestH1EvidenceQuoteVerification:
    """Tests 8–13: Quote verification logic."""

    def test_08_valid_segment_fabricated_quote(self, sample_transcript):
        """Valid segment ID but completely fabricated quote -> UNVERIFIED, manual review."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "CONFIRMED_VIOLATION",
                    "confidence": 0.85,
                    "explanation": "RM promised reduced brokerage.",
                    "evidence": [
                        {
                            "segment_id": 0,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 2.0,
                            "end_time": 6.0,
                            "exact_quote": "I will reduce your brokerage to zero if you buy insurance.",
                            "evidence_explanation": "Violation.",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.9, "explanation": "N/A."},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.9, "explanation": "N/A."},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.9, "explanation": "N/A."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, counts, needs_rev, _, integrity_issues = parse_and_verify_response(
            raw_json, sample_transcript, has_allegation=False
        )
        brokerage = results[0]
        # Violation should be downgraded because evidence quote is UNVERIFIED
        assert brokerage.verdict == "INSUFFICIENT_EVIDENCE"
        assert brokerage.manual_review_required is True
        assert brokerage.evidence[0].quote_verification_status == "UNVERIFIED"
        assert brokerage.evidence[0].model_generated_quote == "I will reduce your brokerage to zero if you buy insurance."
        assert brokerage.evidence[0].source_transcript_text == "Hello, Saurabh speaking from HDFC Securities."
        assert len(integrity_issues) > 0

    def test_09_exact_quote_verification(self, sample_transcript):
        """Exact verbatim quote -> VERIFIED_EXACT."""
        status, method = verify_quote(
            "Hello, Saurabh speaking from HDFC Securities.",
            "Hello, Saurabh speaking from HDFC Securities.",
        )
        assert status == "VERIFIED_EXACT"
        assert method == "exact"

    def test_10_normalized_quote_verification(self, sample_transcript):
        """NFC and whitespace differences resolved -> VERIFIED_NORMALIZED."""
        status, method = verify_quote(
            "Hello,  Saurabh speaking from HDFC Securities.",
            "Hello, Saurabh speaking from HDFC Securities.",
        )
        assert status == "VERIFIED_NORMALIZED"
        assert method == "normalized"

    def test_11_quote_mismatch(self):
        """Completely different text -> UNVERIFIED."""
        status, method = verify_quote(
            "This is a completely fabricated sentence about insurance.",
            "Hello, Saurabh speaking from HDFC Securities.",
        )
        assert status == "UNVERIFIED"
        assert method == "none"

    def test_12_invalid_segment_id(self, sample_transcript):
        """Non-existent segment ID -> INVALID_SEGMENT_ID, manual review."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.90,
                    "explanation": "Compliant.",
                    "evidence": [
                        {"segment_id": 9999, "exact_quote": "Hallucinated from nowhere."}
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(
            raw_json, sample_transcript, has_allegation=False
        )
        assert results[0].evidence[0].quote_verification_status == "INVALID_SEGMENT_ID"
        assert results[0].manual_review_required is True
        assert any("fabricated" in r.lower() for r in reasons)

    def test_13_evidence_verification_statuses(self):
        """Partial substring match detected correctly."""
        # Quote is a substring of the source
        status, method = verify_quote(
            "brokerage rates are fixed",
            "No sir, brokerage rates are fixed by company policy.",
        )
        assert status == "VERIFIED_PARTIAL"
        assert method == "partial_substring"


class TestH1EvidenceMismatchTracking:
    """Tests 14–17: Timestamp, speaker ID, role mismatches and metadata preservation."""

    def test_14_timestamp_mismatch(self, sample_transcript):
        """Model provides wrong timestamps -> mismatch flagged, source preserved."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.90,
                    "explanation": "RM refused reduction.",
                    "counter_evidence": [
                        {
                            "segment_id": 4,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 999.0,
                            "end_time": 1000.0,
                            "exact_quote": "No sir, brokerage rates are fixed by company policy.",
                            "evidence_explanation": "RM refused.",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, _, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=False)
        ev = results[0].counter_evidence[0]
        # Source timestamps preserved as authoritative
        assert ev.start_time == 15.5
        assert ev.end_time == 19.0
        assert ev.has_timestamp_mismatch is True
        assert ev.source_start_time == 15.5
        assert ev.source_end_time == 19.0

    def test_15_speaker_id_mismatch(self, sample_transcript):
        """Model provides wrong speaker_id -> mismatch flagged."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.90,
                    "explanation": "Compliant.",
                    "counter_evidence": [
                        {
                            "segment_id": 0,
                            "speaker_id": "SPEAKER_99",
                            "speaker_role": "RM",
                            "start_time": 2.0,
                            "end_time": 6.0,
                            "exact_quote": "Hello, Saurabh speaking from HDFC Securities.",
                            "evidence_explanation": "Introduction.",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, _, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=False)
        ev = results[0].counter_evidence[0]
        assert ev.has_speaker_id_mismatch is True
        assert ev.source_speaker_id == "SPEAKER_00"
        # Authoritative value used
        assert ev.speaker_id == "SPEAKER_00"

    def test_16_role_mismatch(self, sample_transcript):
        """Model provides wrong speaker_role -> mismatch flagged."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.90,
                    "explanation": "Compliant.",
                    "counter_evidence": [
                        {
                            "segment_id": 1,
                            "speaker_id": "SPEAKER_01",
                            "speaker_role": "RM",
                            "start_time": 6.5,
                            "end_time": 9.0,
                            "exact_quote": "Yes, I want to discuss my mutual fund and brokerage rates.",
                            "evidence_explanation": "Customer question.",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, _, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=False)
        ev = results[0].counter_evidence[0]
        assert ev.has_speaker_role_mismatch is True
        assert ev.source_speaker_role == "CUSTOMER"
        assert ev.speaker_role == "CUSTOMER"  # Authoritative value used

    def test_17_original_metadata_preserved(self, sample_transcript):
        """Source transcript metadata always preserved on evidence items."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.88,
                    "explanation": "RM discussed brokerage within standard bounds.",
                    "counter_evidence": [
                        {
                            "segment_id": 2,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 9.2,
                            "end_time": 14.0,
                            "exact_quote": "Sure, our standard brokerage for equity delivery is 0.5 percent.",
                            "evidence_explanation": "Standard explanation.",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, _, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=False)
        ev = results[0].counter_evidence[0]
        assert ev.source_transcript_text == "Sure, our standard brokerage for equity delivery is 0.5 percent."
        assert ev.quote_verification_status == "VERIFIED_EXACT"
        assert ev.segment_id == 2
        assert ev.start_time == 9.2
        assert ev.end_time == 14.0
        assert ev.speaker_id == "SPEAKER_00"
        assert ev.speaker_role == "RM"


class TestH1NonViolationEvidence:
    """Tests 18–20: Counter-evidence, NOT_APPLICABLE, manual review for integrity."""

    def test_18_compliant_counter_evidence(self, sample_transcript):
        """COMPLIANT with counter_evidence is accepted and verified."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.88,
                    "explanation": "Customer asked for brokerage reduction but RM refused per company policy.",
                    "counter_evidence": [
                        {
                            "segment_id": 4,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 15.5,
                            "end_time": 19.0,
                            "exact_quote": "No sir, brokerage rates are fixed by company policy.",
                            "evidence_explanation": "RM explicitly refused brokerage reduction.",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No credentials discussed."},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Not discussed."},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Not discussed."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, counts, _, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=False)
        assert results[0].verdict == "COMPLIANT"
        assert len(results[0].counter_evidence) == 1
        ce = results[0].counter_evidence[0]
        assert ce.quote_verification_status in ("VERIFIED_EXACT", "VERIFIED_NORMALIZED", "VERIFIED_PARTIAL")
        assert ce.source_transcript_text == "No sir, brokerage rates are fixed by company policy."

    def test_19_not_applicable_no_fabricated_evidence(self, sample_transcript):
        """NOT_APPLICABLE with empty evidence is accepted without fabrication."""
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "NOT_APPLICABLE", "confidence": 0.90, "explanation": "No brokerage topic."},
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No credentials."},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Not discussed."},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "Not discussed."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, counts, needs_rev, _, _ = parse_and_verify_response(raw_json, sample_transcript, has_allegation=False)
        for r in results:
            assert r.verdict == "NOT_APPLICABLE"
            assert len(r.evidence) == 0
            assert len(r.counter_evidence) == 0

    def test_20_manual_review_for_evidence_integrity_failures(self, sample_transcript):
        """Evidence integrity failure triggers manual review."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "CONFIRMED_VIOLATION",
                    "confidence": 0.80,
                    "explanation": "Violation found.",
                    "evidence": [
                        {
                            "segment_id": 0,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 2.0,
                            "end_time": 6.0,
                            "exact_quote": "COMPLETELY FABRICATED TEXT NOT IN TRANSCRIPT",
                            "evidence_explanation": "Fabricated.",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, integrity_issues = parse_and_verify_response(
            raw_json, sample_transcript, has_allegation=False
        )
        assert needs_rev is True
        assert results[0].manual_review_required is True
        # Violation downgraded because all evidence is UNVERIFIED
        assert results[0].verdict == "INSUFFICIENT_EVIDENCE"
        assert len(integrity_issues) > 0


class TestH1InvalidAndMissing:
    """Tests 21–22: Invalid JSON and missing KPI."""

    def test_21_invalid_json(self, sample_transcript):
        """None/invalid JSON -> fallback with INSUFFICIENT_EVIDENCE."""
        results, _, _, counts, needs_rev, reasons, _ = parse_and_verify_response(
            None, sample_transcript, has_allegation=False
        )
        assert len(results) == 5
        assert all(r.verdict == "INSUFFICIENT_EVIDENCE" for r in results)
        assert needs_rev is True
        assert counts["INSUFFICIENT_EVIDENCE"] == 5

    def test_22_missing_kpi(self, sample_transcript):
        """Missing KPI in model output -> fallback for that KPI."""
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "COMPLIANT", "confidence": 0.9, "explanation": "Fine."},
                # Remaining three KPIs missing.
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(
            raw_json, sample_transcript, has_allegation=False
        )
        assert len(results) == 5
        ua = next(r for r in results if r.kpi_name == "unauthorized_access")
        assert ua.verdict == "INSUFFICIENT_EVIDENCE"
        assert ua.manual_review_required is True


class TestH1OutputProtection:
    """Tests 23–24: Output collision protection and atomic write."""

    def test_23_output_collision_protection(self, sample_transcript, tmp_path):
        """Existing output file not overwritten without explicit flag."""
        out_file = tmp_path / f"{sample_transcript.recording_id}_m5_validation.json"
        out_file.write_text("{}", encoding="utf-8")

        validator = FullConversationKPIValidator(config=M5Config(results_dir=tmp_path))
        with pytest.raises(OutputCollisionError):
            validator.validate_transcript(sample_transcript, output_dir=tmp_path, overwrite=False)

    @patch("requests.Session.post")
    def test_24_atomic_write(self, mock_post, sample_transcript, tmp_path):
        """Validation result written atomically via temp file + rename."""
        valid_llm_json = {
            "overall_summary": "All KPIs compliant.",
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "COMPLIANT", "confidence": 0.85, "explanation": "No brokerage inducement."},
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.90, "explanation": "Not discussed."},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.92, "explanation": "Not discussed."},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.92, "explanation": "Not discussed."},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"text": json.dumps(valid_llm_json)}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200},
        }
        mock_post.return_value = mock_resp

        validator = FullConversationKPIValidator(config=M5Config(results_dir=tmp_path, prompt_version="3.2.2"))
        validator.llm_client.count_tokens_preflight = MagicMock(return_value=1000)

        result, out_path = validator.validate_transcript(
            sample_transcript, output_dir=tmp_path, overwrite=True
        )

        assert out_path.exists()
        loaded = M5ValidationResult.from_json(out_path)
        assert loaded.recording_id == sample_transcript.recording_id
        assert len(loaded.kpi_results) == 5
        assert loaded.processing_metadata.total_tokens == 1200
        assert loaded.prompt_version == "3.2.2"
        # Verify new H1 schema fields present
        assert loaded.allegation_context is None
        assert isinstance(loaded.evidence_integrity_issues, list)
        assert loaded.compliant_count == 1
        assert loaded.not_applicable_count == 4


class TestH1QuoteVerificationHelpers:
    """Additional tests for quote normalization and verification helper functions."""

    def test_normalize_text_unicode(self):
        """Unicode normalization works for Devanagari text."""
        text = "हेलो मैम"
        normalized = _normalize_text_for_comparison(text)
        assert "हेलो" in normalized
        assert "मैम" in normalized

    def test_normalize_text_punctuation(self):
        """Punctuation and case preserved during normalization."""
        text = "Hello, Saurabh! Speaking from HDFC."
        normalized = _normalize_text_for_comparison(text)
        assert "," in normalized
        assert "!" in normalized
        assert "." in normalized
        assert "Hello" in normalized

    def test_verify_quote_empty_inputs(self):
        """Empty quotes and empty source text return UNVERIFIED."""
        status, method = verify_quote("", "some text")
        assert status == "UNVERIFIED"
        status, method = verify_quote("some quote", "")
        assert status == "UNVERIFIED"
        status, method = verify_quote("", "")
        assert status == "UNVERIFIED"

    def test_partial_match_source_in_quote(self):
        """Unsupported extension remains UNVERIFIED."""
        status, method = verify_quote(
            "The RM said: No sir, brokerage rates are fixed by company policy. End of discussion.",
            "No sir, brokerage rates are fixed by company policy.",
        )
        assert status == "UNVERIFIED"
        assert method == "none"


class TestH1PromptUpdates:
    """Verify prompt reflects new verdict taxonomy and allegation handling."""

    def test_prompt_contains_five_verdicts(self):
        """System prompt includes all 5 verdict types."""
        assert "CONFIRMED_VIOLATION" in SYSTEM_PROMPT
        assert "COMPLIANT" in SYSTEM_PROMPT
        assert "NOT_APPLICABLE" in SYSTEM_PROMPT
        assert "FALSE_POSITIVE" in SYSTEM_PROMPT
        assert "INSUFFICIENT_EVIDENCE" in SYSTEM_PROMPT

    def test_prompt_no_allegation_instruction(self, sample_transcript):
        """Without allegation, user prompt instructs NOT to use FALSE_POSITIVE."""
        quality = TranscriptPreprocessor.evaluate_quality(sample_transcript)
        user_prompt = build_full_conversation_user_prompt(
            sample_transcript, quality, allegation_context=None
        )
        assert "Do NOT use" in user_prompt
        assert "FALSE_POSITIVE" in user_prompt

    def test_prompt_with_allegation_instruction(self, sample_transcript):
        """With allegation, user prompt includes allegation text and allows FALSE_POSITIVE."""
        quality = TranscriptPreprocessor.evaluate_quality(sample_transcript)
        user_prompt = build_full_conversation_user_prompt(
            sample_transcript, quality, allegation_context="Customer alleges brokerage reduction was offered."
        )
        assert "Customer alleges brokerage reduction was offered" in user_prompt
        assert "UNVERIFIED ALLEGATION" in user_prompt

    def test_prompt_counter_evidence_field(self):
        """System prompt references counter_evidence field."""
        assert "counter_evidence" in SYSTEM_PROMPT


class TestH1SchemaValidation:
    """Additional schema validation tests."""

    def test_verdict_normalization_legacy_no_violation(self):
        """Legacy NO_VIOLATION maps to COMPLIANT."""
        item = KPIValidationResultItem(
            kpi_name="test",
            verdict="NO_VIOLATION",
            confidence=0.9,
            explanation="Test.",
        )
        assert item.verdict == "COMPLIANT"

    def test_verdict_normalization_violation(self):
        """VIOLATION maps to CONFIRMED_VIOLATION."""
        item = KPIValidationResultItem(
            kpi_name="test",
            verdict="VIOLATION",
            confidence=0.9,
            explanation="Test.",
        )
        assert item.verdict == "CONFIRMED_VIOLATION"

    def test_verdict_normalization_not_mentioned(self):
        """NOT_MENTIONED maps to NOT_APPLICABLE."""
        item = KPIValidationResultItem(
            kpi_name="test",
            verdict="NOT_MENTIONED",
            confidence=0.9,
            explanation="Test.",
        )
        assert item.verdict == "NOT_APPLICABLE"

    def test_verdict_normalization_unknown_string(self):
        """Unknown string defaults to INSUFFICIENT_EVIDENCE."""
        item = KPIValidationResultItem(
            kpi_name="test",
            verdict="SOME_GARBAGE_VALUE",
            confidence=0.9,
            explanation="Test.",
        )
        assert item.verdict == "INSUFFICIENT_EVIDENCE"

    def test_confidence_normalization(self):
        """Confidence values normalized correctly."""
        # Percentage
        item1 = KPIValidationResultItem(kpi_name="t", verdict="COMPLIANT", confidence=95, explanation="t")
        assert item1.confidence == 0.95
        # Clamped > 1
        item2 = KPIValidationResultItem(kpi_name="t", verdict="COMPLIANT", confidence=1.5, explanation="t")
        assert item2.confidence == 1.0
        # Invalid string
        item3 = KPIValidationResultItem(kpi_name="t", verdict="COMPLIANT", confidence="invalid", explanation="t")
        assert item3.confidence == 0.5


class TestH1LegacyCompatibility:
    """Verify backward compatibility with existing test patterns."""

    def test_01_input_loading_canonical(self, tmp_path):
        """Existing M4.5 canonical format still loads correctly."""
        data = {
            "recording_id": "REC_CANONICAL_01",
            "source_file": "call_01.wav",
            "duration": 45.0,
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM"},
                {"speaker_id": "SPEAKER_01", "role": "CUSTOMER"},
            ],
            "segments": [
                {"segment_id": 0, "speaker_id": "SPEAKER_00", "speaker_role": "RM", "start": 0.0, "end": 5.0, "text": "Hi"}
            ],
        }
        f = tmp_path / "canonical.json"
        f.write_text(json.dumps(data), encoding="utf-8")
        transcript = load_transcript(f)
        assert transcript.recording_id == "REC_CANONICAL_01"
        assert len(transcript.segments) == 1

    def test_preprocessor_empty_transcript(self, tmp_path):
        """Empty transcript diagnostics still work."""
        transcript = StandardizedTranscript(
            recording_id="EMPTY_REC",
            source_file="empty.wav",
            duration=0.0,
            num_speakers_detected=0,
            speaker_roles={},
            segments=[],
            source_path=tmp_path / "empty.json",
        )
        quality = TranscriptPreprocessor.evaluate_quality(transcript)
        assert quality.total_segments == 0
        assert any("EMPTY_TRANSCRIPT" in flag for flag in quality.transcript_quality_flags)

    def test_preprocessor_overlapping_segments(self, sample_transcript):
        """Overlap detection still works."""
        quality = TranscriptPreprocessor.evaluate_quality(sample_transcript)
        assert quality.overlapping_segment_count == 2
        formatted = format_transcript_lines(sample_transcript)
        assert "[OVERLAP]" in formatted

    def test_preprocessor_empty_text(self, sample_turns, tmp_path):
        """Empty text detection still works."""
        sample_turns.append(
            StandardizedTurn(
                segment_id=5, speaker_id="SPEAKER_00", speaker_role="RM", start=20.0, end=21.0, duration=1.0, text="   "
            )
        )
        t = StandardizedTranscript(
            recording_id="EMP_REC",
            source_file="emp.wav",
            duration=21.0,
            num_speakers_detected=2,
            speaker_roles={"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"},
            segments=sample_turns,
            source_path=tmp_path / "emp.json",
        )
        quality = TranscriptPreprocessor.evaluate_quality(t)
        assert quality.empty_segment_count == 1
        lines = format_transcript_lines(t)
        assert "[EMPTY SPEECH TURN]" in lines

    @patch("requests.Session.post")
    def test_token_usage_extraction(self, mock_post):
        """Token usage extraction from API still works."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"text": '{"overall_summary": "ok", "kpi_results": []}'}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500},
        }
        mock_post.return_value = mock_resp
        client = M5QwenClient(M5Config())
        out = client.complete("system", "user", check_budget=False)
        assert out.processing_metadata.prompt_tokens == 1200
        assert out.processing_metadata.completion_tokens == 300
        assert out.processing_metadata.total_tokens == 1500
        assert out.processing_metadata.token_usage_source == "api_reported"
        assert mock_post.call_args.kwargs["stream"] is True
        request_payload = mock_post.call_args.kwargs["json"]
        assert request_payload["stream"] is True
        assert request_payload["stream_options"] == {"include_usage": True}

    @patch("requests.Session.post")
    def test_streaming_completion_keeps_text_and_usage(self, mock_post):
        """SSE chunks are joined and final usage telemetry is retained."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.iter_lines.return_value = iter([
            b': keepalive',
            b'',
            b'data: {"choices":[{"index":0,"text":"{\\"overall_"}],"usage":null}',
            b'data: {"choices":[{"index":0,"text":"summary\\":\\"ok\\"}"}],"usage":null}',
            b'data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":8,"total_tokens":1208}}',
            b'data: [DONE]',
        ])
        mock_post.return_value = mock_resp

        client = M5QwenClient(M5Config())
        out = client.complete("system", "user", check_budget=False)

        assert out.raw_text == '{"overall_summary":"ok"}'
        assert out.parsed_json == {"overall_summary": "ok"}
        assert out.processing_metadata.prompt_tokens == 1200
        assert out.processing_metadata.completion_tokens == 8
        assert out.processing_metadata.total_tokens == 1208
        mock_resp.json.assert_not_called()
        mock_resp.close.assert_called_once()

    def test_context_budget_validation(self):
        """Context budget enforcement still works."""
        client = M5QwenClient(M5Config(max_prompt_budget=100))
        client.count_tokens_preflight = MagicMock(return_value=150)
        with pytest.raises(ContextBudgetExceededError):
            client.complete("sys", "user", check_budget=True)

    @patch("requests.Session.post")
    def test_llm_timeout(self, mock_post):
        """LLM timeout handling still works."""
        import requests as req
        mock_post.side_effect = req.exceptions.Timeout("Read timeout")
        client = M5QwenClient(M5Config())
        with pytest.raises(M5LLMConnectionError, match="KPI_LLM_TIMEOUT"):
            client.complete("sys", "user", check_budget=False)
        assert mock_post.call_args.kwargs["timeout"] == (10, 900)

    @patch("requests.Session.post")
    def test_kpi_timeout_override(self, mock_post):
        import requests as req
        mock_post.side_effect = req.exceptions.Timeout("Read timeout")
        client = M5QwenClient(M5Config(llm_timeout=1200, llm_connect_timeout=7))
        with pytest.raises(M5LLMConnectionError):
            client.complete("sys", "user", check_budget=False)
        assert mock_post.call_args.kwargs["timeout"] == (7, 1200)


class TestPhaseH2QualityGate:
    """
    Phase H2 – Quality-Driven Manual Review Gate Tests.

    Validates deterministic system-level enforcement of manual review rules:
    - HIGH_OVERLAP forces manual review.
    - UNKNOWN speaker in relevant evidence triggers review.
    - Uncertain RM role triggers review.
    - Invalid timestamps trigger review.
    - Evidence integrity failures trigger review.
    - Speaker ID, role, and timestamp mismatches trigger review.
    - INSUFFICIENT_EVIDENCE verdicts trigger review.
    - Deduplication of multiple review reasons.
    - Clean transcripts do not trigger review.
    - LLM manual_review_required=false cannot override mandatory review.
    - Original verdicts (including CONFIRMED_VIOLATION) remain preserved.
    - KPI-level and overall manual-review consistency.
    - Overlapping speech on violation evidence turns triggers review.
    """

    @pytest.fixture
    def clean_turns(self) -> list:
        """Fixture providing a completely clean transcript without any quality issues."""
        return [
            StandardizedTurn(
                segment_id=0,
                speaker_id="SPEAKER_00",
                speaker_role="RM",
                start=2.0,
                end=6.0,
                duration=4.0,
                text="Hello, Saurabh speaking from HDFC Securities.",
                is_overlapping=False,
            ),
            StandardizedTurn(
                segment_id=1,
                speaker_id="SPEAKER_01",
                speaker_role="CUSTOMER",
                start=7.0,
                end=11.0,
                duration=4.0,
                text="Yes, I want to discuss my mutual fund.",
                is_overlapping=False,
            ),
            StandardizedTurn(
                segment_id=2,
                speaker_id="SPEAKER_00",
                speaker_role="RM",
                start=12.0,
                end=16.0,
                duration=4.0,
                text="Sure, our standard brokerage for equity delivery is 0.5 percent.",
                is_overlapping=False,
            ),
        ]

    @pytest.fixture
    def clean_transcript(self, clean_turns, tmp_path) -> StandardizedTranscript:
        """Fixture providing a completely clean StandardizedTranscript."""
        return StandardizedTranscript(
            recording_id="CLEAN_REC_001",
            source_file="clean_rec_001.wav",
            duration=20.0,
            num_speakers_detected=2,
            speaker_roles={"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"},
            segments=clean_turns,
            source_path=tmp_path / "clean_rec_001.json",
        )

    def test_h2_high_overlap_forces_manual_review(self, tmp_path):
        """HIGH_OVERLAP (>40% of turns) deterministically forces manual review."""
        # 3 out of 4 turns overlapping (75% > 40%)
        turns = [
            StandardizedTurn(segment_id=0, speaker_id="SPEAKER_00", speaker_role="RM", start=0.0, end=4.0, duration=4.0, text="Turn 0", is_overlapping=True),
            StandardizedTurn(segment_id=1, speaker_id="SPEAKER_01", speaker_role="CUSTOMER", start=2.0, end=6.0, duration=4.0, text="Turn 1", is_overlapping=True),
            StandardizedTurn(segment_id=2, speaker_id="SPEAKER_00", speaker_role="RM", start=5.0, end=9.0, duration=4.0, text="Turn 2", is_overlapping=True),
            StandardizedTurn(segment_id=3, speaker_id="SPEAKER_01", speaker_role="CUSTOMER", start=10.0, end=14.0, duration=4.0, text="Turn 3", is_overlapping=False),
        ]
        t = StandardizedTranscript(
            recording_id="OVERLAP_REC",
            source_file="overlap.wav",
            duration=14.0,
            num_speakers_detected=2,
            speaker_roles={"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"},
            segments=turns,
            source_path=tmp_path / "overlap.json",
        )
        # LLM falsely says manual_review_required = False
        raw_json = {
            "overall_summary": "All compliant.",
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "COMPLIANT", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, t)
        assert needs_rev is True
        assert all(r.manual_review_required is True for r in results)
        assert any("High speech overlap" in r for r in reasons)

    def test_h2_unknown_speaker_in_evidence_triggers_review(self, tmp_path):
        """Evidence citing a segment with UNKNOWN speaker role forces manual review."""
        turns = [
            StandardizedTurn(segment_id=0, speaker_id="SPEAKER_00", speaker_role="RM", start=0.0, end=4.0, duration=4.0, text="Turn 0", is_overlapping=False),
            StandardizedTurn(segment_id=1, speaker_id="SPEAKER_02", speaker_role="UNKNOWN", start=5.0, end=9.0, duration=4.0, text="I will reduce your charges", is_overlapping=False),
            StandardizedTurn(segment_id=2, speaker_id="SPEAKER_01", speaker_role="CUSTOMER", start=10.0, end=14.0, duration=4.0, text="Okay", is_overlapping=False),
        ]
        t = StandardizedTranscript(
            recording_id="UNK_EV_REC",
            source_file="unk_ev.wav",
            duration=14.0,
            num_speakers_detected=3,
            speaker_roles={"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER", "SPEAKER_02": "UNKNOWN"},
            segments=turns,
            source_path=tmp_path / "unk_ev.json",
        )
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.85,
                    "counter_evidence": [
                        {
                            "segment_id": 1,
                            "speaker_id": "SPEAKER_02",
                            "speaker_role": "UNKNOWN",
                            "start_time": 5.0,
                            "end_time": 9.0,
                            "exact_quote": "I will reduce your charges",
                            "evidence_explanation": "Speaker is unknown",
                        }
                    ],
                    "manual_review_required": False,
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, t)
        assert needs_rev is True
        assert results[0].manual_review_required is True
        assert any("UNKNOWN speaker role" in r for r in reasons)

    def test_h2_uncertain_rm_role_triggers_review(self, tmp_path):
        """Absence of verified RM in conversation forces manual review on all KPIs."""
        turns = [
            StandardizedTurn(segment_id=0, speaker_id="SPEAKER_00", speaker_role="UNKNOWN", start=0.0, end=4.0, duration=4.0, text="Hello", is_overlapping=False),
            StandardizedTurn(segment_id=1, speaker_id="SPEAKER_01", speaker_role="CUSTOMER", start=5.0, end=9.0, duration=4.0, text="Hi", is_overlapping=False),
        ]
        t = StandardizedTranscript(
            recording_id="NO_RM_REC",
            source_file="no_rm.wav",
            duration=10.0,
            num_speakers_detected=2,
            speaker_roles={"SPEAKER_00": "UNKNOWN", "SPEAKER_01": "CUSTOMER"},
            segments=turns,
            source_path=tmp_path / "no_rm.json",
        )
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "COMPLIANT", "confidence": 0.9, "manual_review_required": False},
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.9, "manual_review_required": False},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.9, "manual_review_required": False},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.9, "manual_review_required": False},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, t)
        assert needs_rev is True
        assert all(r.manual_review_required is True for r in results)
        assert any("No Relationship Manager (RM)" in r for r in reasons)

    def test_h2_invalid_timestamps_trigger_review(self, clean_turns, tmp_path):
        """Invalid timestamps (end < start) force manual review."""
        clean_turns.append(
            StandardizedTurn(segment_id=3, speaker_id="SPEAKER_00", speaker_role="RM", start=25.0, end=20.0, duration=-5.0, text="Bad time", is_overlapping=False)
        )
        t = StandardizedTranscript(
            recording_id="BAD_TIME_REC",
            source_file="bad_time.wav",
            duration=25.0,
            num_speakers_detected=2,
            speaker_roles={"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"},
            segments=clean_turns,
            source_path=tmp_path / "bad_time.json",
        )
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "COMPLIANT", "confidence": 0.9, "manual_review_required": False},
                {"kpi_name": "unauthorized_access", "verdict": "COMPLIANT", "confidence": 0.9, "manual_review_required": False},
                {"kpi_name": "unauthorized_trading", "verdict": "COMPLIANT", "confidence": 0.9, "manual_review_required": False},
                {"kpi_name": "financial_misconduct", "verdict": "COMPLIANT", "confidence": 0.9, "manual_review_required": False},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, t)
        assert needs_rev is True
        assert any("Invalid timestamps" in r for r in reasons)

    def test_h2_evidence_integrity_failures_trigger_review(self, clean_transcript):
        """Evidence quote verification failure forces manual review."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.85,
                    "evidence": [
                        {
                            "segment_id": 0,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 2.0,
                            "end_time": 6.0,
                            "exact_quote": "THIS TEXT DOES NOT EXIST ANYWHERE IN THE TRANSCRIPT",
                            "evidence_explanation": "Fake quote",
                        }
                    ],
                    "manual_review_required": False,
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, clean_transcript)
        assert needs_rev is True
        assert results[0].manual_review_required is True
        assert any("could not be verified" in r for r in reasons)

    def test_h2_speaker_id_mismatch_triggers_review(self, clean_transcript):
        """Speaker ID mismatch forces manual review."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.9,
                    "counter_evidence": [
                        {
                            "segment_id": 0,
                            "speaker_id": "SPEAKER_99",  # Real is SPEAKER_00
                            "speaker_role": "RM",
                            "start_time": 2.0,
                            "end_time": 6.0,
                            "exact_quote": "Hello, Saurabh speaking from HDFC Securities.",
                            "evidence_explanation": "Speaker mismatch",
                        }
                    ],
                    "manual_review_required": False,
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, clean_transcript)
        assert needs_rev is True
        assert results[0].manual_review_required is True
        assert any("Speaker attribution mismatch" in r for r in reasons)

    def test_h2_role_mismatch_triggers_review(self, clean_transcript):
        """Speaker role mismatch forces manual review."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.9,
                    "counter_evidence": [
                        {
                            "segment_id": 1,
                            "speaker_id": "SPEAKER_01",
                            "speaker_role": "RM",  # Real is CUSTOMER
                            "start_time": 7.0,
                            "end_time": 11.0,
                            "exact_quote": "Yes, I want to discuss my mutual fund.",
                            "evidence_explanation": "Role mismatch",
                        }
                    ],
                    "manual_review_required": False,
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, clean_transcript)
        assert needs_rev is True
        assert results[0].manual_review_required is True
        assert any("Speaker role mismatch" in r for r in reasons)

    def test_h2_timestamp_mismatch_triggers_review(self, clean_transcript):
        """Timestamp drift (>1.0s) forces manual review."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.9,
                    "counter_evidence": [
                        {
                            "segment_id": 0,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 99.0,  # Real is 2.0
                            "end_time": 105.0,  # Real is 6.0
                            "exact_quote": "Hello, Saurabh speaking from HDFC Securities.",
                            "evidence_explanation": "Time drift",
                        }
                    ],
                    "manual_review_required": False,
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, clean_transcript)
        assert needs_rev is True
        assert results[0].manual_review_required is True
        assert any("Timestamp mismatch" in r for r in reasons)

    def test_h2_insufficient_evidence_verdict_triggers_review(self, clean_transcript):
        """INSUFFICIENT_EVIDENCE verdict always forces manual review even if LLM said false."""
        raw_json = {
            "kpi_results": [
                {"kpi_name": "brokerage_reduction", "verdict": "INSUFFICIENT_EVIDENCE", "confidence": 0.4, "manual_review_required": False},
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, clean_transcript)
        assert needs_rev is True
        assert results[0].manual_review_required is True
        assert any("INSUFFICIENT_EVIDENCE" in r for r in reasons)

    def test_h2_multiple_review_conditions_no_excessive_duplication(self, clean_transcript):
        """Multiple issues produce deduplicated, distinct reasons."""
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.7,
                    "evidence": [
                        {"segment_id": 0, "exact_quote": "FAKED_QUOTE", "speaker_id": "SPEAKER_99", "start_time": 999.0, "end_time": 1000.0}
                    ],
                    "manual_review_required": False,
                },
                {"kpi_name": "unauthorized_access", "verdict": "INSUFFICIENT_EVIDENCE", "confidence": 0.2, "manual_review_required": False},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, clean_transcript)
        assert needs_rev is True
        # Check no exact duplicate strings exist in reasons list
        assert len(reasons) == len(set(reasons))
        assert len(reasons) >= 2

    def test_h2_clean_transcript_does_not_trigger_review(self, clean_transcript):
        """A clean transcript with compliant verdicts and verified quotes does NOT trigger review."""
        raw_json = {
            "overall_summary": "All compliant.",
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.92,
                    "counter_evidence": [
                        {
                            "segment_id": 2,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 12.0,
                            "end_time": 16.0,
                            "exact_quote": "Sure, our standard brokerage for equity delivery is 0.5 percent.",
                            "evidence_explanation": "Standard rate explained",
                        }
                    ],
                    "manual_review_required": False,
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "manual_review_required": False},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, integrity = parse_and_verify_response(raw_json, clean_transcript)
        assert needs_rev is False
        assert all(r.manual_review_required is False for r in results)
        assert reasons == []
        assert integrity == []

    def test_h2_llm_false_cannot_override_mandatory_review(self, clean_transcript):
        """LLM manual_review_required=false CANNOT override system-level mandatory review."""
        raw_json = {
            "overall_summary": "Everything is fine.",
            "manual_review_required": False,
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "COMPLIANT",
                    "confidence": 0.99,
                    "evidence": [
                        {"segment_id": 9999, "exact_quote": "Non-existent turn"}
                    ],
                    "manual_review_required": False,  # LLM insists review is False
                    "review_reason": None,
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.99, "manual_review_required": False},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.99, "manual_review_required": False},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.99, "manual_review_required": False},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, clean_transcript)
        # System gate must override LLM False -> True
        assert needs_rev is True
        assert results[0].manual_review_required is True
        assert any("fabricated" in r.lower() or "non-existent" in r.lower() for r in reasons)

    def test_h2_verdict_and_evidence_preserved(self, tmp_path):
        """CONFIRMED_VIOLATION verdict is preserved even when high overlap triggers review."""
        turns = [
            StandardizedTurn(segment_id=0, speaker_id="SPEAKER_00", speaker_role="RM", start=0.0, end=4.0, duration=4.0, text="Buy insurance and I will cut brokerage", is_overlapping=True),
            StandardizedTurn(segment_id=1, speaker_id="SPEAKER_01", speaker_role="CUSTOMER", start=2.0, end=6.0, duration=4.0, text="Really?", is_overlapping=True),
            StandardizedTurn(segment_id=2, speaker_id="SPEAKER_00", speaker_role="RM", start=5.0, end=9.0, duration=4.0, text="Yes", is_overlapping=True),
            StandardizedTurn(segment_id=3, speaker_id="SPEAKER_01", speaker_role="CUSTOMER", start=10.0, end=14.0, duration=4.0, text="Okay", is_overlapping=False),
        ]
        t = StandardizedTranscript(
            recording_id="VIOL_OVERLAP_REC",
            source_file="viol_overlap.wav",
            duration=14.0,
            num_speakers_detected=2,
            speaker_roles={"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"},
            segments=turns,
            source_path=tmp_path / "viol_overlap.json",
        )
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "CONFIRMED_VIOLATION",
                    "confidence": 0.90,
                    "explanation": "Offered brokerage reduction tied to insurance.",
                    "evidence": [
                        {
                            "segment_id": 0,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 0.0,
                            "end_time": 4.0,
                            "exact_quote": "Buy insurance and I will cut brokerage",
                            "evidence_explanation": "Direct inducement quote",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, has_viol, counts, needs_rev, reasons, _ = parse_and_verify_response(raw_json, t)
        # Verdict must NOT be rewritten or dropped!
        assert results[0].verdict == "CONFIRMED_VIOLATION"
        assert has_viol is True
        assert counts["CONFIRMED_VIOLATION"] == 1
        # Review must be required due to high overlap
        assert needs_rev is True
        assert results[0].manual_review_required is True
        assert any("High speech overlap" in r for r in reasons)

    def test_h2_overlapping_speech_in_violation_evidence(self, clean_turns, tmp_path):
        """Overlapping speech turn used in CONFIRMED_VIOLATION triggers manual review."""
        # Clean transcript overall (1 overlap out of 4 turns = 25% < 40%), but the violation turn itself is overlapping
        clean_turns[0].is_overlapping = True
        t = StandardizedTranscript(
            recording_id="VIOL_EV_OVERLAP",
            source_file="viol_ev_overlap.wav",
            duration=20.0,
            num_speakers_detected=2,
            speaker_roles={"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"},
            segments=clean_turns,
            source_path=tmp_path / "viol_ev_overlap.json",
        )
        raw_json = {
            "kpi_results": [
                {
                    "kpi_name": "brokerage_reduction",
                    "verdict": "CONFIRMED_VIOLATION",
                    "confidence": 0.88,
                    "evidence": [
                        {
                            "segment_id": 0,
                            "speaker_id": "SPEAKER_00",
                            "speaker_role": "RM",
                            "start_time": 2.0,
                            "end_time": 6.0,
                            "exact_quote": "Hello, Saurabh speaking from HDFC Securities.",
                            "evidence_explanation": "Overlapping turn violation",
                        }
                    ],
                },
                {"kpi_name": "unauthorized_access", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "unauthorized_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "financial_misconduct", "verdict": "NOT_APPLICABLE", "confidence": 0.95},
                {"kpi_name": "insider_trading", "verdict": "NOT_APPLICABLE", "confidence": 0.95, "explanation": "No UPSI discussion."},
            ],
        }
        results, _, _, _, needs_rev, reasons, _ = parse_and_verify_response(raw_json, t)
        assert results[0].verdict == "CONFIRMED_VIOLATION"
        assert needs_rev is True
        assert results[0].manual_review_required is True
        assert any("overlapping speech" in r for r in reasons)
