"""
Unit Tests for Manual Ground-Truth Evaluation of M4.5 Speaker Role Classification.

Tests:
1. Correct speaker-level predictions (100% match on RM and CUSTOMER).
2. Incorrect speaker-level predictions (mismatches).
3. Exclusion of UNKNOWN ground-truth segments without penalizing the model.
4. Detection of conflicting ground-truth segment labels and exclusion from scoring.
5. Handling of missing or UNKNOWN model predictions as unclassified.
6. Case-insensitive role normalization ('Customer' vs 'CUSTOMER').
7. Presence of the small sample size warning.
8. Segment-level agreement calculation and mismatch tracking.
9. Saving of JSON and TXT evaluation reports.
"""

import json
from pathlib import Path

import pytest

from app.classification.manual_evaluator import (
    ManualRoleEvaluator,
    normalize_role,
)


@pytest.fixture
def sample_ground_truth_data() -> dict:
    """Sample manual ground truth with 2 speakers, some UNKNOWN segments, and no conflicts."""
    return {
        "recording_id": "TEST_EVAL_001",
        "source_file": "test_eval_001.wav",
        "duration": 100.0,
        "num_speakers_detected": 2,
        "speaker_stats": [
            {"speaker_id": "SPEAKER_00", "role": "RM", "total_segments": 3},
            {"speaker_id": "SPEAKER_01", "role": "Customer", "total_segments": 3},
        ],
        "segments": [
            {"segment_id": 0, "speaker_id": "SPEAKER_00", "speaker_role": "RM", "text": "Hello Saurabh here from HDFC Securities"},
            {"segment_id": 1, "speaker_id": "SPEAKER_00", "speaker_role": "UNKNOWN", "text": "Haan ji"},  # Filler excluded
            {"segment_id": 2, "speaker_id": "SPEAKER_00", "speaker_role": "RM", "text": "Reviewing your portfolio"},
            {"segment_id": 3, "speaker_id": "SPEAKER_01", "speaker_role": "Customer", "text": "I had some queries regarding demat"},
            {"segment_id": 4, "speaker_id": "SPEAKER_01", "speaker_role": "UNKNOWN", "text": "[Noise]"},  # Noise excluded
            {"segment_id": 5, "speaker_id": "SPEAKER_01", "speaker_role": "Customer", "text": "Can you check my fund balance?"},
        ],
    }


@pytest.fixture
def sample_prediction_data() -> dict:
    """Sample Qwen role-enriched prediction data matching ground truth."""
    return {
        "recording_id": "TEST_EVAL_001",
        "source_file": "test_eval_001.wav",
        "classification_model": "qwen2.5-14b-instruct",
        "speaker_roles": [
            {
                "speaker_id": "SPEAKER_00",
                "role": "RM",
                "confidence_level": "HIGH",
                "requires_manual_review": False,
                "reasoning": "Introduced as HDFC Securities RM.",
                "evidence": ["[00:00] Hello Saurabh here"],
            },
            {
                "speaker_id": "SPEAKER_01",
                "role": "CUSTOMER",
                "confidence_level": "HIGH",
                "requires_manual_review": False,
                "reasoning": "Asked demat and fund balance queries.",
                "evidence": ["[00:03] I had some queries"],
            },
        ],
        "segments": [
            {"segment_id": 0, "speaker_id": "SPEAKER_00", "speaker_role": "RM", "text": "Hello Saurabh here from HDFC Securities"},
            {"segment_id": 1, "speaker_id": "SPEAKER_00", "speaker_role": "RM", "text": "Haan ji"},
            {"segment_id": 2, "speaker_id": "SPEAKER_00", "speaker_role": "RM", "text": "Reviewing your portfolio"},
            {"segment_id": 3, "speaker_id": "SPEAKER_01", "speaker_role": "CUSTOMER", "text": "I had some queries regarding demat"},
            {"segment_id": 4, "speaker_id": "SPEAKER_01", "speaker_role": "CUSTOMER", "text": "[Noise]"},
            {"segment_id": 5, "speaker_id": "SPEAKER_01", "speaker_role": "CUSTOMER", "text": "Can you check my fund balance?"},
        ],
    }


class TestManualRoleEvaluator:
    """Test suite for manual role evaluation logic."""

    def test_normalize_role(self):
        assert normalize_role("RM") == "RM"
        assert normalize_role("rm") == "RM"
        assert normalize_role("Relationship_Manager") == "RM"
        assert normalize_role("Customer") == "CUSTOMER"
        assert normalize_role("customer") == "CUSTOMER"
        assert normalize_role("CLIENT") == "CUSTOMER"
        assert normalize_role("UNKNOWN") == "UNKNOWN"
        assert normalize_role(None) == "UNKNOWN"

    def test_derive_ground_truth_clean(self, sample_ground_truth_data):
        speakers, unk_excluded = ManualRoleEvaluator.derive_ground_truth(sample_ground_truth_data)
        assert len(speakers) == 2
        assert unk_excluded == 2  # segments 1 and 4

        spk0 = speakers["SPEAKER_00"]
        assert spk0.derived_role == "RM"
        assert spk0.has_conflict is False
        assert spk0.unknown_segments == 1
        assert spk0.non_unknown_segments == 2

        spk1 = speakers["SPEAKER_01"]
        assert spk1.derived_role == "CUSTOMER"
        assert spk1.has_conflict is False
        assert spk1.unknown_segments == 1
        assert spk1.non_unknown_segments == 2

    def test_derive_ground_truth_with_conflict(self):
        conflict_gt = {
            "segments": [
                {"speaker_id": "SPEAKER_00", "speaker_role": "RM"},
                {"speaker_id": "SPEAKER_00", "speaker_role": "Customer"},  # Conflicting turn!
                {"speaker_id": "SPEAKER_01", "speaker_role": "Customer"},
            ]
        }
        speakers, _ = ManualRoleEvaluator.derive_ground_truth(conflict_gt)
        assert speakers["SPEAKER_00"].has_conflict is True
        assert speakers["SPEAKER_00"].derived_role == "CONFLICT"
        assert speakers["SPEAKER_01"].has_conflict is False
        assert speakers["SPEAKER_01"].derived_role == "CUSTOMER"

    def test_evaluate_perfect_match(self, tmp_path, sample_ground_truth_data, sample_prediction_data):
        gt_file = tmp_path / "gt.json"
        pred_file = tmp_path / "pred.json"
        gt_file.write_text(json.dumps(sample_ground_truth_data), encoding="utf-8")
        pred_file.write_text(json.dumps(sample_prediction_data), encoding="utf-8")

        report = ManualRoleEvaluator.evaluate(gt_file, pred_file)

        assert report.recording_id == "TEST_EVAL_001"
        assert report.verified_speakers_evaluated == 2
        assert report.correct_speaker_classifications == 2
        assert report.incorrect_speaker_classifications == 0
        assert report.unclassified_predictions == 0
        assert report.speaker_accuracy_percentage == 100.0
        assert report.prediction_coverage_percentage == 100.0
        assert report.rm_f1 == 100.0
        assert report.customer_f1 == 100.0
        assert report.macro_f1 == 100.0
        assert report.unknown_gt_segments_excluded == 2

        # Warning must be present
        assert "Small Evaluation Sample" in report.sample_size_warning

    def test_evaluate_incorrect_prediction(self, tmp_path, sample_ground_truth_data, sample_prediction_data):
        # Invert predictions
        sample_prediction_data["speaker_roles"] = [
            {"speaker_id": "SPEAKER_00", "role": "CUSTOMER"},
            {"speaker_id": "SPEAKER_01", "role": "RM"},
        ]
        gt_file = tmp_path / "gt.json"
        pred_file = tmp_path / "pred.json"
        gt_file.write_text(json.dumps(sample_ground_truth_data), encoding="utf-8")
        pred_file.write_text(json.dumps(sample_prediction_data), encoding="utf-8")

        report = ManualRoleEvaluator.evaluate(gt_file, pred_file)

        assert report.verified_speakers_evaluated == 2
        assert report.correct_speaker_classifications == 0
        assert report.incorrect_speaker_classifications == 2
        assert report.speaker_accuracy_percentage == 0.0
        assert report.macro_f1 == 0.0

    def test_evaluate_unclassified_prediction(self, tmp_path, sample_ground_truth_data, sample_prediction_data):
        # Model returns UNKNOWN for SPEAKER_01
        sample_prediction_data["speaker_roles"] = [
            {"speaker_id": "SPEAKER_00", "role": "RM"},
            {"speaker_id": "SPEAKER_01", "role": "UNKNOWN"},
        ]
        gt_file = tmp_path / "gt.json"
        pred_file = tmp_path / "pred.json"
        gt_file.write_text(json.dumps(sample_ground_truth_data), encoding="utf-8")
        pred_file.write_text(json.dumps(sample_prediction_data), encoding="utf-8")

        report = ManualRoleEvaluator.evaluate(gt_file, pred_file)

        assert report.verified_speakers_evaluated == 2
        assert report.correct_speaker_classifications == 1
        assert report.incorrect_speaker_classifications == 0
        assert report.unclassified_predictions == 1
        assert report.speaker_accuracy_percentage == 50.0
        assert report.prediction_coverage_percentage == 50.0
        assert report.confusion_matrix["CUSTOMER"]["UNCLASSIFIED"] == 1

    def test_evaluate_conflicting_ground_truth_excluded(self, tmp_path, sample_ground_truth_data, sample_prediction_data):
        # Introduce conflict on SPEAKER_00 in GT
        sample_ground_truth_data["segments"].append(
            {"segment_id": 6, "speaker_id": "SPEAKER_00", "speaker_role": "Customer", "text": "Conflict!"}
        )
        gt_file = tmp_path / "gt.json"
        pred_file = tmp_path / "pred.json"
        gt_file.write_text(json.dumps(sample_ground_truth_data), encoding="utf-8")
        pred_file.write_text(json.dumps(sample_prediction_data), encoding="utf-8")

        report = ManualRoleEvaluator.evaluate(gt_file, pred_file)

        # SPEAKER_00 is excluded from scoring due to conflict
        assert report.unscored_conflicting_speakers == 1
        assert report.verified_speakers_evaluated == 1  # Only SPEAKER_01
        assert report.correct_speaker_classifications == 1
        assert report.speaker_accuracy_percentage == 100.0

    def test_segment_level_agreement(self, tmp_path, sample_ground_truth_data, sample_prediction_data):
        # Change 1 segment in prediction to cause mismatch
        sample_prediction_data["segments"][0]["speaker_role"] = "CUSTOMER"  # GT was RM
        gt_file = tmp_path / "gt.json"
        pred_file = tmp_path / "pred.json"
        gt_file.write_text(json.dumps(sample_ground_truth_data), encoding="utf-8")
        pred_file.write_text(json.dumps(sample_prediction_data), encoding="utf-8")

        report = ManualRoleEvaluator.evaluate(gt_file, pred_file)

        assert report.segment_agreement is not None
        sa = report.segment_agreement
        assert sa.total_segments == 6
        assert sa.unknown_gt_segments_excluded == 2  # seg 1 and 4
        assert sa.evaluated_segments == 4
        assert sa.matching_segments == 3
        assert sa.mismatching_segments == 1
        assert sa.segment_agreement_percentage == 75.0

    def test_save_reports_generates_json_and_txt(self, tmp_path, sample_ground_truth_data, sample_prediction_data):
        gt_file = tmp_path / "gt.json"
        pred_file = tmp_path / "pred.json"
        gt_file.write_text(json.dumps(sample_ground_truth_data), encoding="utf-8")
        pred_file.write_text(json.dumps(sample_prediction_data), encoding="utf-8")

        report = ManualRoleEvaluator.evaluate(gt_file, pred_file)
        out_dir = tmp_path / "reports"
        json_path, txt_path = ManualRoleEvaluator.save_reports(report, out_dir)

        assert json_path.exists()
        assert txt_path.exists()
        assert "M4.5 SPEAKER ROLE CLASSIFICATION" in txt_path.read_text(encoding="utf-8")
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["speaker_accuracy_percentage"] == 100.0
