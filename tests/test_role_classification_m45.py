"""
Unit Tests for M4.5 Automatic RM vs Customer Speaker Role Classification.

Tests:
1. ChatML prompt formatting and robust JSON parsing.
2. Correct RM and CUSTOMER identification from conversational evidence.
3. Anti-heuristic flipped speaker roles (SPEAKER_00 as Customer, SPEAKER_01 as RM).
4. Insufficient evidence / ambiguous conversations resulting in UNKNOWN.
5. Multi-lingual prompt construction (Hindi, Hinglish, Gujarati, English).
6. Overlapping turns annotation and uncertainty markers.
7. Safeguards: Duplicate role detection (e.g. multiple RMs).
8. Safeguards: Low turn count (< 3 turns) manual review flagging.
9. Safeguards: Heavy overlap contamination (> 50% overlap) flagging.
10. Robust fallback on malformed JSON or API connection failures.
11. Output overwrite protection (refusal by default, allowed with explicit flag).
12. Original input JSON immutability.
13. Ground-truth evaluation metrics (accuracy, precision, recall, F1, confusion matrix).
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from app.classification.evaluator import RoleEvaluator
from app.classification.llm_client import (
    LLMConnectionError,
    LLMResponseError,
    QwenLLMClient,
)
from app.classification.role_classifier import (
    OutputAlreadyExistsError,
    RoleClassifier,
)
from app.classification.role_prompt import (
    SYSTEM_PROMPT,
    build_dialogue_transcript,
    build_user_prompt,
)
from app.classification.role_schema import (
    RoleEnrichedTranscript,
    SpeakerRoleClassification,
)
from app.classification.role_validator import (
    create_fallback_classification,
    validate_classification,
)
from app.diarization.speaker_wise_schema import (
    SpeakerStats,
    SpeakerWiseDiarizedTranscript,
    SpeakerWiseSegment,
)


@pytest.fixture
def sample_speaker_wise_transcript() -> SpeakerWiseDiarizedTranscript:
    """Create a realistic sample M4 speaker-wise transcript with mixed languages and overlaps."""
    segments = [
        SpeakerWiseSegment(
            segment_id=0,
            speaker_id="SPEAKER_00",
            speaker_role="UNKNOWN",
            start=2.14,
            end=6.03,
            duration=3.89,
            clip_start=1.94,
            clip_end=6.23,
            clip_duration=4.29,
            text="नमस्कार, मैं HDFC सिक्योरिटीज से सौरभ बोल रहा हूँ।",
            status="SUCCESS",
            is_overlapping=False,
            overlap_with_segments=[],
            overlap_duration_seconds=0.0,
        ),
        SpeakerWiseSegment(
            segment_id=1,
            speaker_id="SPEAKER_01",
            speaker_role="UNKNOWN",
            start=6.35,
            end=8.10,
            duration=1.75,
            clip_start=6.15,
            clip_end=8.30,
            clip_duration=2.15,
            text="हाँ सौरभ जी, बताइए। मेरा डीमैट अकाउंट का कुछ अपडेट है?",
            status="SUCCESS",
            is_overlapping=False,
            overlap_with_segments=[],
            overlap_duration_seconds=0.0,
        ),
        SpeakerWiseSegment(
            segment_id=2,
            speaker_id="SPEAKER_00",
            speaker_role="UNKNOWN",
            start=8.25,
            end=12.50,
            duration=4.25,
            clip_start=8.05,
            clip_end=12.70,
            clip_duration=4.65,
            text="जी मैम, आपका पोर्टफोलियो रिव्यू किया है। HDFC Balanced Advantage Fund में SIP शुरू कर सकते हैं।",
            status="SUCCESS",
            is_overlapping=True,
            overlap_with_segments=[3],
            overlap_duration_seconds=1.2,
        ),
        SpeakerWiseSegment(
            segment_id=3,
            speaker_id="SPEAKER_01",
            speaker_role="UNKNOWN",
            start=11.30,
            end=14.00,
            duration=2.70,
            clip_start=11.10,
            clip_end=14.20,
            clip_duration=3.10,
            text="બરાબર છે, पण मागच्या महिन्यात मला लॉस झाला होता.",
            status="SUCCESS",
            is_overlapping=True,
            overlap_with_segments=[2],
            overlap_duration_seconds=1.2,
        ),
        SpeakerWiseSegment(
            segment_id=4,
            speaker_id="SPEAKER_00",
            speaker_role="UNKNOWN",
            start=14.20,
            end=18.00,
            duration=3.80,
            clip_start=14.00,
            clip_end=18.20,
            clip_duration=4.20,
            text="You can track your holdings on the HDFC SKY mobile app anytime.",
            status="SUCCESS",
            is_overlapping=False,
            overlap_with_segments=[],
            overlap_duration_seconds=0.0,
        ),
    ]

    stats = [
        SpeakerStats(
            speaker_id="SPEAKER_00",
            role="UNKNOWN",
            total_segments=3,
            total_words=35,
            total_talk_time_seconds=11.94,
            talk_time_percentage=60.0,
            first_segment_start=2.14,
            last_segment_end=18.00,
        ),
        SpeakerStats(
            speaker_id="SPEAKER_01",
            role="UNKNOWN",
            total_segments=2,
            total_words=20,
            total_talk_time_seconds=4.45,
            talk_time_percentage=40.0,
            first_segment_start=6.35,
            last_segment_end=14.00,
        ),
    ]

    return SpeakerWiseDiarizedTranscript(
        recording_id="TEST_CALL_M45_001",
        source_file="test_call_m45_001.wav",
        duration=20.0,
        num_speakers_detected=2,
        pipeline_type="speaker_wise_bodhan",
        transcription_scope="padded_clip",
        diarization_provider="pyannote",
        diarization_model="pyannote/speaker-diarization-community-1",
        diarization_endpoint="http://122.170.2.205:7092",
        stt_provider="bodhan_ai",
        stt_model="Indic-Transcribe-Flex",
        stt_endpoint="http://122.170.2.205:7091",
        stt_lang="hi",
        padding_ms=200.0,
        total_turns_extracted=5,
        successful_transcriptions=5,
        empty_transcriptions=0,
        failed_transcriptions=0,
        overlapping_segments_count=2,
        overlapping_pairs_count=1,
        processing_time_seconds=5.0,
        segments=segments,
        speaker_stats=stats,
        full_transcript="Sample transcript text",
        status="SUCCESS",
    )


class TestLLMClient:
    """Test suite for QwenLLMClient."""

    def test_format_chatml_prompt(self):
        client = QwenLLMClient(base_url="http://mock:7093", model="qwen2.5-14b-instruct")
        prompt = client.format_chatml_prompt(
            system_prompt="You are an analyst.",
            user_prompt="Analyze this call.",
        )
        assert "<|im_start|>system\nYou are an analyst.<|im_end|>" in prompt
        assert "<|im_start|>user\nAnalyze this call.<|im_end|>" in prompt
        assert prompt.endswith("<|im_start|>assistant\n")

    def test_extract_json_payload_markdown_code_block(self):
        client = QwenLLMClient(base_url="http://mock:7093")
        raw = "```json\n{\n  \"role\": \"RM\",\n  \"confidence\": \"HIGH\"\n}\n```"
        payload = client.extract_json_payload(raw)
        assert payload == {"role": "RM", "confidence": "HIGH"}

    def test_extract_json_payload_raw(self):
        client = QwenLLMClient(base_url="http://mock:7093")
        raw = '  {"status": "ok", "count": 2}  '
        payload = client.extract_json_payload(raw)
        assert payload == {"status": "ok", "count": 2}

    def test_extract_json_payload_invalid_raises_response_error(self):
        client = QwenLLMClient(base_url="http://mock:7093")
        with pytest.raises(LLMResponseError):
            client.extract_json_payload("This is plain text with no json at all.")

    @patch("requests.Session.post")
    def test_generate_completion_timeout_raises_connection_error(self, mock_post):
        mock_post.side_effect = requests.exceptions.Timeout("Connection timed out")
        client = QwenLLMClient(base_url="http://mock:7093", timeout=10)
        with pytest.raises(LLMConnectionError):
            client.generate_completion("prompt")


class TestRolePromptConstruction:
    """Test prompt building and multi-lingual/overlap handling."""

    def test_prompt_includes_overlap_and_stats(self, sample_speaker_wise_transcript):
        prompt = build_user_prompt(sample_speaker_wise_transcript)
        assert "TEST_CALL_M45_001" in prompt
        assert "SPEAKER_00" in prompt
        assert "SPEAKER_01" in prompt
        assert "[OVERLAP - Joint speech, individual attribution unavailable]" in prompt
        assert "HDFC सिक्योरिटीज" in prompt
        assert "ડીમેટ" in prompt or "लॉस झाला होता" in prompt or "HDFC Balanced Advantage" in prompt

    def test_dialogue_formatting(self, sample_speaker_wise_transcript):
        dialogue = build_dialogue_transcript(sample_speaker_wise_transcript.segments)
        lines = dialogue.strip().split("\n")
        assert len(lines) == 5
        assert "[00:02.14 -> 00:06.03] SPEAKER_00: नमस्कार, मैं HDFC सिक्योरिटीज से सौरभ बोल रहा हूँ।" in lines[0]


class TestRoleClassificationLogic:
    """Test classification logic with mocked LLM responses."""

    def test_correct_rm_and_customer_classification(self, sample_speaker_wise_transcript, tmp_path):
        mock_llm_response = {
            "classification_summary": "SPEAKER_00 is RM from HDFC Securities; SPEAKER_01 is Customer inquiring on demat.",
            "speaker_roles": [
                {
                    "speaker_id": "SPEAKER_00",
                    "role": "RM",
                    "evidence": ["[00:02.14 -> 00:06.03] मैं HDFC सिक्योरिटीज से सौरभ बोल रहा हूँ"],
                    "reasoning": "Introduced himself as representative of HDFC Securities and recommended fund.",
                    "confidence_level": "HIGH",
                    "requires_manual_review": False,
                    "review_reason": None,
                },
                {
                    "speaker_id": "SPEAKER_01",
                    "role": "CUSTOMER",
                    "evidence": ["[00:06.35 -> 00:08.10] मेरा डीमैट अकाउंट का कुछ अपडेट है?"],
                    "reasoning": "Account holder asking for demat account updates and past portfolio loss.",
                    "confidence_level": "HIGH",
                    "requires_manual_review": False,
                    "review_reason": None,
                },
            ],
        }

        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = mock_llm_response

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, json_p, txt_p = classifier.classify_transcript(sample_speaker_wise_transcript)

        assert enriched.recording_id == "TEST_CALL_M45_001"
        assert json_p.exists()
        assert txt_p.exists()
        assert enriched.get_role_for_speaker("SPEAKER_00") == "RM"
        assert enriched.get_role_for_speaker("SPEAKER_01") == "CUSTOMER"
        # Note: SPEAKER_01 has 2 turns (< 3 turns), so validator flags manual review as per safeguard
        assert enriched.requires_manual_review is True

        # Verify segments have populated speaker_role
        assert enriched.segments[0].speaker_role == "RM"
        assert enriched.segments[1].speaker_role == "CUSTOMER"

    def test_flipped_speaker_roles_anti_heuristic(self, sample_speaker_wise_transcript, tmp_path):
        """Verify classifier correctly assigns SPEAKER_00 as CUSTOMER and SPEAKER_01 as RM."""
        mock_llm_response = {
            "classification_summary": "SPEAKER_00 is Customer; SPEAKER_01 is RM.",
            "speaker_roles": [
                {
                    "speaker_id": "SPEAKER_00",
                    "role": "CUSTOMER",
                    "evidence": ["Customer discussing account"],
                    "reasoning": "Account holder asking question.",
                    "confidence_level": "HIGH",
                    "requires_manual_review": False,
                },
                {
                    "speaker_id": "SPEAKER_01",
                    "role": "RM",
                    "evidence": ["RM giving guidance"],
                    "reasoning": "Representative giving advisory guidance.",
                    "confidence_level": "HIGH",
                    "requires_manual_review": False,
                },
            ],
        }

        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = mock_llm_response

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, _, _ = classifier.classify_transcript(sample_speaker_wise_transcript)

        assert enriched.get_role_for_speaker("SPEAKER_00") == "CUSTOMER"
        assert enriched.get_role_for_speaker("SPEAKER_01") == "RM"

    def test_insufficient_evidence_assigns_unknown(self, sample_speaker_wise_transcript, tmp_path):
        """Verify lack of evidence forces UNKNOWN role and manual review."""
        mock_llm_response = {
            "classification_summary": "Insufficient dialogue to identify roles.",
            "speaker_roles": [
                {
                    "speaker_id": "SPEAKER_00",
                    "role": "UNKNOWN",
                    "evidence": [],
                    "reasoning": "Not enough evidence to attribute role.",
                    "confidence_level": "LOW",
                    "requires_manual_review": True,
                },
                {
                    "speaker_id": "SPEAKER_01",
                    "role": "UNKNOWN",
                    "evidence": [],
                    "reasoning": "Short ambiguous greeting.",
                    "confidence_level": "LOW",
                    "requires_manual_review": True,
                },
            ],
        }

        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = mock_llm_response

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, _, _ = classifier.classify_transcript(sample_speaker_wise_transcript)

        assert enriched.get_role_for_speaker("SPEAKER_00") == "UNKNOWN"
        assert enriched.get_role_for_speaker("SPEAKER_01") == "UNKNOWN"
        assert enriched.requires_manual_review is True


class TestSafeguardsAndValidation:
    """Test domain constraints, conflict resolution, and fallbacks."""

    def test_duplicate_rm_conflict_flagged(self, sample_speaker_wise_transcript):
        raw_response = {
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM", "evidence": ["quote 1"], "reasoning": "r1"},
                {"speaker_id": "SPEAKER_01", "role": "RM", "evidence": ["quote 2"], "reasoning": "r2"},
            ]
        }
        roles, summary, requires_review, reasons = validate_classification(
            raw_response=raw_response,
            transcript=sample_speaker_wise_transcript,
        )
        assert requires_review is True
        assert any("Conflicting roles detected" in r for r in reasons)

    def test_evidence_quotes_not_required_preserves_role(self, sample_speaker_wise_transcript):
        """Phase 2.1: Evidence quotes are no longer required; reasoning justifies classification."""
        raw_response = {
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM", "evidence": [], "reasoning": "Claimed RM without quotes"},
                {"speaker_id": "SPEAKER_01", "role": "CUSTOMER", "reasoning": "Inquired on portfolio"},
            ]
        }
        roles, summary, requires_review, reasons = validate_classification(
            raw_response=raw_response,
            transcript=sample_speaker_wise_transcript,
        )
        spk0 = next(r for r in roles if r.speaker_id == "SPEAKER_00")
        assert spk0.role == "RM"
        assert spk0.evidence == []
        assert spk0.reasoning == "Claimed RM without quotes"

    def test_missing_justification_downgrades_to_unknown(self, sample_speaker_wise_transcript):
        """When neither reasoning nor evidence is provided, classification is downgraded to UNKNOWN."""
        raw_response = {
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM", "evidence": [], "reasoning": ""},
                {"speaker_id": "SPEAKER_01", "role": "CUSTOMER", "evidence": [], "reasoning": "No reasoning provided."},
            ]
        }
        roles, summary, requires_review, reasons = validate_classification(
            raw_response=raw_response,
            transcript=sample_speaker_wise_transcript,
        )
        spk0 = next(r for r in roles if r.speaker_id == "SPEAKER_00")
        assert spk0.role == "UNKNOWN"
        assert spk0.confidence_level == "LOW"
        assert spk0.requires_manual_review is True

    def test_heavy_overlap_contamination_flagged(self, sample_speaker_wise_transcript):
        # In sample transcript, SPEAKER_01 has 2 turns, 1 is overlapping (50%).
        # Let's add another overlapping turn to SPEAKER_01 to make it 2/3 = 66% overlapping
        sample_speaker_wise_transcript.segments.append(
            SpeakerWiseSegment(
                segment_id=5,
                speaker_id="SPEAKER_01",
                speaker_role="UNKNOWN",
                start=18.5,
                end=20.0,
                duration=1.5,
                clip_start=18.3,
                clip_end=20.0,
                clip_duration=1.7,
                text="Overlap speech",
                status="SUCCESS",
                is_overlapping=True,
                overlap_with_segments=[4],
                overlap_duration_seconds=1.0,
            )
        )
        raw_response = {
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM", "evidence": ["quote 1"], "reasoning": "r1"},
                {"speaker_id": "SPEAKER_01", "role": "CUSTOMER", "evidence": ["quote 2"], "reasoning": "r2"},
            ]
        }
        roles, _, requires_review, reasons = validate_classification(
            raw_response=raw_response,
            transcript=sample_speaker_wise_transcript,
        )
        assert requires_review is True
        assert any("heavily overlap" in r for r in reasons)

    def test_fallback_on_llm_exception(self, sample_speaker_wise_transcript, tmp_path):
        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.side_effect = LLMConnectionError("Server 500 internal error")

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, json_p, txt_p = classifier.classify_transcript(sample_speaker_wise_transcript)

        assert enriched.get_role_for_speaker("SPEAKER_00") == "UNKNOWN"
        assert enriched.get_role_for_speaker("SPEAKER_01") == "UNKNOWN"
        assert enriched.requires_manual_review is True
        assert "fallback" in enriched.classification_summary.lower()


class TestOverwriteProtectionAndImmutability:
    """Test output collision prevention and original transcript immutability."""

    def test_output_overwrite_protection_refusal(self, sample_speaker_wise_transcript, tmp_path):
        # Pre-create output files
        json_file = tmp_path / f"{sample_speaker_wise_transcript.recording_id}.json"
        txt_file = tmp_path / f"{sample_speaker_wise_transcript.recording_id}.txt"
        json_file.write_text("{}", encoding="utf-8")
        txt_file.write_text("dummy", encoding="utf-8")

        mock_client = MagicMock(spec=QwenLLMClient)
        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)

        with pytest.raises(OutputAlreadyExistsError):
            classifier.classify_transcript(sample_speaker_wise_transcript, overwrite=False)

    def test_output_overwrite_allowed_when_flag_set(self, sample_speaker_wise_transcript, tmp_path):
        json_file = tmp_path / f"{sample_speaker_wise_transcript.recording_id}.json"
        txt_file = tmp_path / f"{sample_speaker_wise_transcript.recording_id}.txt"
        json_file.write_text("{}", encoding="utf-8")
        txt_file.write_text("dummy", encoding="utf-8")

        mock_llm_response = {
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM", "evidence": ["ev"], "reasoning": "r"},
                {"speaker_id": "SPEAKER_01", "role": "CUSTOMER", "evidence": ["ev"], "reasoning": "r"},
            ]
        }
        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = mock_llm_response

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, _, _ = classifier.classify_transcript(sample_speaker_wise_transcript, overwrite=True)

        assert json_file.read_text(encoding="utf-8") != "{}"
        assert txt_file.read_text(encoding="utf-8") != "dummy"

    def test_original_input_json_remains_unchanged(self, sample_speaker_wise_transcript, tmp_path):
        input_file = tmp_path / "original_m4_transcript.json"
        sample_speaker_wise_transcript.save_json(input_file)
        original_bytes = input_file.read_bytes()

        mock_llm_response = {
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM", "evidence": ["ev"], "reasoning": "r"},
                {"speaker_id": "SPEAKER_01", "role": "CUSTOMER", "evidence": ["ev"], "reasoning": "r"},
            ]
        }
        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = mock_llm_response

        output_dir = tmp_path / "enriched_output"
        classifier = RoleClassifier(llm_client=mock_client, output_dir=output_dir)
        classifier.classify_file(input_file)

        # Confirm original file bytes remain 100% unchanged
        assert input_file.read_bytes() == original_bytes


class TestEvaluatorMetrics:
    """Test evaluation computation against ground truth."""

    def test_evaluator_metrics_perfect_match(self):
        preds = [
            SpeakerRoleClassification(
                speaker_id="SPEAKER_00",
                role="RM",
                evidence=["intro"],
                reasoning="intro",
                confidence_level="HIGH",
                requires_manual_review=False,
            ),
            SpeakerRoleClassification(
                speaker_id="SPEAKER_01",
                role="CUSTOMER",
                evidence=["account"],
                reasoning="account",
                confidence_level="HIGH",
                requires_manual_review=False,
            ),
        ]
        gt = {"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"}

        res = RoleEvaluator.evaluate(preds, gt, recording_id="TEST_001")
        assert res.total_speakers == 2
        assert res.correct_predictions == 2
        assert res.incorrect_predictions == 0
        assert res.unknown_predictions == 0
        assert res.accuracy == 100.0
        assert res.role_metrics["RM"].precision == 100.0
        assert res.role_metrics["RM"].recall == 100.0
        assert res.role_metrics["CUSTOMER"].precision == 100.0
        assert res.role_metrics["CUSTOMER"].recall == 100.0

    def test_evaluator_unknown_treated_as_incorrect(self):
        """Strict Rule: UNKNOWN is counted as incorrect when ground truth is RM or CUSTOMER."""
        preds = [
            SpeakerRoleClassification(
                speaker_id="SPEAKER_00",
                role="UNKNOWN",
                evidence=[],
                reasoning="Ambiguous",
                confidence_level="LOW",
                requires_manual_review=True,
            ),
            SpeakerRoleClassification(
                speaker_id="SPEAKER_01",
                role="CUSTOMER",
                evidence=["account"],
                reasoning="account",
                confidence_level="HIGH",
                requires_manual_review=False,
            ),
        ]
        gt = {"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"}

        res = RoleEvaluator.evaluate(preds, gt, recording_id="TEST_002")
        assert res.total_speakers == 2
        assert res.correct_predictions == 1
        assert res.unknown_predictions == 1
        assert res.incorrect_predictions == 0
        assert res.accuracy == 50.0
        # RM recall must be 0% because true RM was predicted as UNKNOWN
        assert res.role_metrics["RM"].recall == 0.0

    def test_evaluator_load_ground_truth_registry(self, tmp_path):
        registry_file = tmp_path / "speaker_role_mappings.json"
        registry_data = {
            "mappings": {
                "CALL_REC_100": {
                    "recording_id": "CALL_REC_100",
                    "source_file": "call_100.wav",
                    "roles": {"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"},
                    "review_status": "COMPLETED",
                }
            }
        }
        registry_file.write_text(json.dumps(registry_data), encoding="utf-8")

        mapping = RoleEvaluator.load_ground_truth_for_recording(
            ground_truth_path=registry_file,
            recording_id="CALL_REC_100",
            source_file="call_100.wav",
        )
        assert mapping == {"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"}


class TestPhase21OutputOptimization:
    """Tests for Phase 2.1: Evidence Removal + max_tokens=1000 optimization."""

    def test_evidence_quotation_generation_not_required_in_prompt(self):
        """Prompt instructs model not to reproduce quotes and omits evidence from expected schema."""
        from app.classification.role_prompt import SYSTEM_PROMPT

        assert "DO NOT reproduce transcript quotations or evidence excerpts" in SYSTEM_PROMPT
        # Expected schema should not demand evidence quotation array
        assert '"evidence":' not in SYSTEM_PROMPT

    def test_compact_json_without_evidence_parsed_and_enriched(self, sample_speaker_wise_transcript, tmp_path):
        """A compact LLM response without any evidence key is parsed and enriched cleanly."""
        compact_llm_response = {
            "classification_summary": "SPEAKER_00 is RM advising on HDFC wealth plans; SPEAKER_01 is Customer inquiring on demat.",
            "speaker_roles": [
                {
                    "speaker_id": "SPEAKER_00",
                    "role": "RM",
                    "reasoning": "Introduced as HDFC Securities wealth desk and presented investment advice.",
                    "confidence_level": "HIGH",
                    "requires_manual_review": False,
                    "review_reason": None,
                },
                {
                    "speaker_id": "SPEAKER_01",
                    "role": "CUSTOMER",
                    "reasoning": "Asked about demat portfolio updates and past losses.",
                    "confidence_level": "HIGH",
                    "requires_manual_review": False,
                    "review_reason": None,
                },
            ],
        }

        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = compact_llm_response

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, json_p, txt_p = classifier.classify_transcript(sample_speaker_wise_transcript)

        assert enriched.recording_id == "TEST_CALL_M45_001"
        assert json_p.exists()
        assert txt_p.exists()

        spk0 = next(r for r in enriched.speaker_roles if r.speaker_id == "SPEAKER_00")
        assert spk0.role == "RM"
        assert spk0.evidence == []  # Preserved as empty list for downstream compatibility
        assert spk0.confidence_level == "HIGH"
        assert "HDFC Securities" in spk0.reasoning

        spk1 = next(r for r in enriched.speaker_roles if r.speaker_id == "SPEAKER_01")
        assert spk1.role == "CUSTOMER"
        assert spk1.evidence == []

        # Segments enriched with business roles
        assert enriched.segments[0].speaker_role == "RM"
        assert enriched.segments[1].speaker_role == "CUSTOMER"

    def test_existing_classification_output_fields_preserved(self, sample_speaker_wise_transcript, tmp_path):
        """All expected fields in SpeakerRoleClassification and RoleEnrichedTranscript remain intact."""
        compact_llm_response = {
            "classification_summary": "Standard advisory interaction.",
            "speaker_roles": [
                {
                    "speaker_id": "SPEAKER_00",
                    "role": "RM",
                    "reasoning": "RM self-identification.",
                    "confidence_level": "HIGH",
                    "requires_manual_review": False,
                    "review_reason": None,
                },
                {
                    "speaker_id": "SPEAKER_01",
                    "role": "CUSTOMER",
                    "reasoning": "Customer inquiries.",
                    "confidence_level": "HIGH",
                    "requires_manual_review": False,
                    "review_reason": None,
                },
            ],
        }

        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = compact_llm_response

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, json_p, txt_p = classifier.classify_transcript(sample_speaker_wise_transcript)

        for sr in enriched.speaker_roles:
            assert hasattr(sr, "speaker_id")
            assert hasattr(sr, "role")
            assert hasattr(sr, "evidence")
            assert hasattr(sr, "reasoning")
            assert hasattr(sr, "confidence_level")
            assert hasattr(sr, "requires_manual_review")
            assert hasattr(sr, "review_reason")
            assert isinstance(sr.evidence, list)

        # Full transcript metadata preserved
        assert hasattr(enriched, "recording_id")
        assert hasattr(enriched, "source_file")
        assert hasattr(enriched, "classification_model")
        assert hasattr(enriched, "classification_timestamp")
        assert hasattr(enriched, "duration")
        assert hasattr(enriched, "num_speakers_detected")
        assert hasattr(enriched, "classification_summary")
        assert hasattr(enriched, "requires_manual_review")
        assert hasattr(enriched, "review_reasons")
        assert hasattr(enriched, "total_turns")
        assert hasattr(enriched, "segments")
        assert hasattr(enriched, "speaker_stats")

    def test_both_speakers_classified_jointly_in_single_request(self, sample_speaker_wise_transcript, tmp_path):
        """Both speakers are classified in exactly 1 LLM request."""
        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = {
            "classification_summary": "Joint classification.",
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM", "reasoning": "Advisor", "confidence_level": "HIGH"},
                {"speaker_id": "SPEAKER_01", "role": "CUSTOMER", "reasoning": "Client", "confidence_level": "HIGH"},
            ],
        }

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, _, _ = classifier.classify_transcript(sample_speaker_wise_transcript)

        assert mock_client.complete_json.call_count == 1
        assert len(enriched.speaker_roles) == 2
        assert {sr.speaker_id for sr in enriched.speaker_roles} == {"SPEAKER_00", "SPEAKER_01"}

    def test_unknown_fallback_when_genuinely_uncertain(self, sample_speaker_wise_transcript, tmp_path):
        """When evidence is insufficient or contradictory, model assigns UNKNOWN and flags review."""
        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = {
            "classification_summary": "Inconclusive dialogue.",
            "speaker_roles": [
                {
                    "speaker_id": "SPEAKER_00",
                    "role": "UNKNOWN",
                    "reasoning": "Speaker only uttered single-word acknowledgments.",
                    "confidence_level": "LOW",
                    "requires_manual_review": True,
                    "review_reason": "Insufficient dialogue to determine role.",
                },
                {
                    "speaker_id": "SPEAKER_01",
                    "role": "UNKNOWN",
                    "reasoning": "Ambiguous call context.",
                    "confidence_level": "LOW",
                    "requires_manual_review": True,
                    "review_reason": "No institutional identity established.",
                },
            ],
        }

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, _, _ = classifier.classify_transcript(sample_speaker_wise_transcript)

        assert enriched.get_role_for_speaker("SPEAKER_00") == "UNKNOWN"
        assert enriched.get_role_for_speaker("SPEAKER_01") == "UNKNOWN"
        assert enriched.requires_manual_review is True

    def test_json_parsing_failure_handling(self, sample_speaker_wise_transcript, tmp_path):
        """Truncated or invalid JSON output triggers automated fallback to UNKNOWN without unhandled crash."""
        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.side_effect = LLMResponseError("Failed to parse JSON from LLM output: Unterminated string")

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, json_p, txt_p = classifier.classify_transcript(sample_speaker_wise_transcript)

        assert json_p.exists()
        assert txt_p.exists()
        assert enriched.get_role_for_speaker("SPEAKER_00") == "UNKNOWN"
        assert enriched.get_role_for_speaker("SPEAKER_01") == "UNKNOWN"
        assert enriched.requires_manual_review is True
        assert any("fallback" in r.lower() or "llm api error" in r.lower() for r in enriched.review_reasons)

    def test_downstream_schema_compatibility(self, sample_speaker_wise_transcript, tmp_path):
        """RoleEnrichedTranscript round-trips via JSON/TXT and supports M5 requirements."""
        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = {
            "classification_summary": "Clean advisory call.",
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM", "reasoning": "HDFC advisor", "confidence_level": "HIGH"},
                {"speaker_id": "SPEAKER_01", "role": "CUSTOMER", "reasoning": "Account holder", "confidence_level": "HIGH"},
            ],
        }

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        enriched, json_p, txt_p = classifier.classify_transcript(sample_speaker_wise_transcript)

        # Verify JSON can be reloaded by RoleEnrichedTranscript.from_json()
        loaded = RoleEnrichedTranscript.from_json(json_p)
        assert loaded.recording_id == enriched.recording_id
        assert len(loaded.segments) == len(enriched.segments)
        assert loaded.get_role_for_speaker("SPEAKER_00") == "RM"
        assert loaded.get_role_for_speaker("SPEAKER_01") == "CUSTOMER"

        # Verify labeled_transcript for downstream M5 prompt builder
        labeled = loaded.labeled_transcript
        assert "[SPEAKER_00] (RM)" in labeled
        assert "[SPEAKER_01] (CUSTOMER)" in labeled

        # Verify TXT output format
        txt_content = txt_p.read_text(encoding="utf-8")
        assert "=== SPEAKER ROLE ASSIGNMENTS ===" in txt_content
        assert "- SPEAKER_00: RM (Confidence: HIGH)" in txt_content

    def test_max_tokens_budget_configured_to_1000(self, sample_speaker_wise_transcript, tmp_path):
        """Classifier passes max_tokens=1000 to complete_json and client defaults to 1000."""
        mock_client = MagicMock(spec=QwenLLMClient)
        mock_client.model = "qwen2.5-14b-instruct"
        mock_client.complete_json.return_value = {
            "classification_summary": "Budget test.",
            "speaker_roles": [
                {"speaker_id": "SPEAKER_00", "role": "RM", "reasoning": "RM", "confidence_level": "HIGH"},
                {"speaker_id": "SPEAKER_01", "role": "CUSTOMER", "reasoning": "Customer", "confidence_level": "HIGH"},
            ],
        }

        classifier = RoleClassifier(llm_client=mock_client, output_dir=tmp_path)
        classifier.classify_transcript(sample_speaker_wise_transcript)

        # Verify max_tokens passed to complete_json is exactly 1000
        _, kwargs = mock_client.complete_json.call_args
        assert kwargs.get("max_tokens") == 1000

        # Verify default in QwenLLMClient
        real_client = QwenLLMClient(base_url="http://mock:7093")
        assert real_client.generate_completion.__defaults__[0] == 1000  # max_tokens default
        assert real_client.complete_json.__defaults__[0] == 1000  # max_tokens default

