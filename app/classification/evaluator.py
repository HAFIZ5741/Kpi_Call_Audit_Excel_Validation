"""
Evaluation and Metrics Module for M4.5 Speaker Role Classification.

Compares model predictions with manually verified ground-truth speaker roles
from speaker_role_mappings.json or custom ground-truth mapping files.

Metrics:
- Total speakers evaluated
- Correct predictions (exact match with ground truth)
- Incorrect predictions (mismatched non-UNKNOWN predictions)
- UNKNOWN predictions (model abstained; counted as incorrect against RM/CUSTOMER ground truth)
- Accuracy: Correct / Total
- Per-role Precision, Recall, and F1 for RM and CUSTOMER
- Confusion Matrix: True vs Predicted
- Manual-review flag count
- Invalid response count
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.classification.role_schema import SpeakerRoleClassification

logger = logging.getLogger("call_audit.classification.evaluator")


@dataclass
class PerRoleMetrics:
    role: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0


@dataclass
class EvaluationResult:
    recording_id: str
    total_speakers: int = 0
    correct_predictions: int = 0
    incorrect_predictions: int = 0
    unknown_predictions: int = 0
    accuracy: float = 0.0
    role_metrics: Dict[str, PerRoleMetrics] = field(default_factory=dict)
    confusion_matrix: Dict[str, Dict[str, int]] = field(default_factory=dict)
    manual_review_count: int = 0
    invalid_response_count: int = 0
    speaker_details: List[Dict[str, Any]] = field(default_factory=list)


class RoleEvaluator:
    """
    Evaluates speaker role classification outputs against verified ground truth.
    """

    @staticmethod
    def load_ground_truth_for_recording(
        ground_truth_path: Path,
        recording_id: str,
        source_file: Optional[str] = None,
    ) -> Optional[Dict[str, str]]:
        """
        Load ground truth speaker roles for a specific recording.
        Supports:
        1. Registry file format (speaker_role_mappings.json with "mappings" dict)
        2. Flat dictionary format ({"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"})
        3. Recording-keyed dictionary ({"recording_id": {"SPEAKER_00": "RM", ...}})
        """
        if not ground_truth_path.exists():
            logger.warning("Ground truth file not found at %s", ground_truth_path)
            return None

        with open(ground_truth_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Case 1: speaker_role_mappings.json format
        if isinstance(data, dict) and "mappings" in data:
            mappings = data["mappings"]
            # Match by recording_id or source_file
            for key, val in mappings.items():
                rec_id = val.get("recording_id", "")
                src_f = val.get("source_file", "")
                if (
                    key == recording_id
                    or rec_id == recording_id
                    or (source_file and (src_f == source_file or source_file.startswith(key) or key in source_file))
                ):
                    roles = val.get("roles", {})
                    logger.info("Found ground truth for %s in registry key %s: %s", recording_id, key, roles)
                    return roles

        # Case 2: Direct speaker mapping {"SPEAKER_00": "RM", ...}
        if isinstance(data, dict) and any(k.startswith("SPEAKER_") for k in data.keys()):
            return data

        # Case 3: Dict of recordings
        if isinstance(data, dict) and recording_id in data:
            val = data[recording_id]
            if isinstance(val, dict) and "roles" in val:
                return val["roles"]
            if isinstance(val, dict):
                return val

        logger.warning("No matching ground truth entry for recording %s in %s", recording_id, ground_truth_path)
        return None

    @staticmethod
    def evaluate(
        predictions: List[SpeakerRoleClassification],
        ground_truth: Dict[str, str],
        recording_id: str = "UNKNOWN",
    ) -> EvaluationResult:
        """
        Compute evaluation metrics comparing predicted roles to ground truth.

        Strict Evaluation Principle:
        - UNKNOWN is counted as an incorrect prediction when ground truth is RM or CUSTOMER.
        - UNKNOWN is NOT counted as a valid match for RM or CUSTOMER.
        """
        res = EvaluationResult(recording_id=recording_id)

        # Standard roles to evaluate
        roles = ["RM", "CUSTOMER"]
        all_labels = ["RM", "CUSTOMER", "UNKNOWN"]

        # Initialize confusion matrix: [True][Pred]
        res.confusion_matrix = {t: {p: 0 for p in all_labels} for t in all_labels}

        role_stats: Dict[str, Dict[str, int]] = {
            r: {"tp": 0, "fp": 0, "fn": 0} for r in roles
        }

        for pred in predictions:
            spk_id = pred.speaker_id
            predicted_role = pred.role.upper()
            if pred.requires_manual_review:
                res.manual_review_count += 1

            if spk_id not in ground_truth:
                logger.warning("Speaker %s not in ground truth mapping", spk_id)
                res.invalid_response_count += 1
                continue

            true_role = ground_truth[spk_id].strip().upper()
            res.total_speakers += 1

            # Populate confusion matrix
            t_key = true_role if true_role in all_labels else "UNKNOWN"
            p_key = predicted_role if predicted_role in all_labels else "UNKNOWN"
            res.confusion_matrix[t_key][p_key] += 1

            is_correct = (predicted_role == true_role and predicted_role != "UNKNOWN")

            if is_correct:
                res.correct_predictions += 1
            else:
                if predicted_role == "UNKNOWN":
                    res.unknown_predictions += 1
                else:
                    res.incorrect_predictions += 1

            # Per-role stats
            for r in roles:
                if true_role == r and predicted_role == r:
                    role_stats[r]["tp"] += 1
                elif true_role != r and predicted_role == r:
                    role_stats[r]["fp"] += 1
                elif true_role == r and predicted_role != r:
                    # Ground truth was r, but predicted was something else (including UNKNOWN)
                    role_stats[r]["fn"] += 1

            res.speaker_details.append({
                "speaker_id": spk_id,
                "predicted_role": predicted_role,
                "true_role": true_role,
                "is_correct": is_correct,
                "confidence": pred.confidence_level,
                "requires_manual_review": pred.requires_manual_review,
            })

        # Calculate accuracy
        if res.total_speakers > 0:
            res.accuracy = round((res.correct_predictions / res.total_speakers) * 100.0, 2)
        else:
            res.accuracy = 0.0

        # Calculate per-role Precision, Recall, F1
        for r in roles:
            tp = role_stats[r]["tp"]
            fp = role_stats[r]["fp"]
            fn = role_stats[r]["fn"]

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

            res.role_metrics[r] = PerRoleMetrics(
                role=r,
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
                precision=round(prec * 100.0, 2),
                recall=round(rec * 100.0, 2),
                f1_score=round(f1 * 100.0, 2),
            )

        return res

    @staticmethod
    def format_report(result: EvaluationResult) -> str:
        """
        Generate human-readable evaluation report with tables and confusion matrix.
        """
        lines = [
            f"=== M4.5 SPEAKER ROLE CLASSIFICATION EVALUATION ===",
            f"Recording ID: {result.recording_id}",
            f"Total Speakers Evaluated: {result.total_speakers}",
            f"Correct Predictions:     {result.correct_predictions}",
            f"Incorrect Predictions:   {result.incorrect_predictions}",
            f"UNKNOWN Predictions:     {result.unknown_predictions}",
            f"Overall Accuracy:        {result.accuracy:.2f}%",
            f"Manual Review Flags:     {result.manual_review_count}",
            f"Invalid / Unmapped:      {result.invalid_response_count}",
            "",
            "--- PER-ROLE PERFORMANCE ---",
            f"{'Role':<10} | {'Precision':<10} | {'Recall':<10} | {'F1 Score':<10} | {'TP':<4} | {'FP':<4} | {'FN':<4}",
            "-" * 65,
        ]

        for r in ["RM", "CUSTOMER"]:
            m = result.role_metrics.get(r, PerRoleMetrics(role=r))
            lines.append(
                f"{m.role:<10} | {m.precision:>9.2f}% | {m.recall:>9.2f}% | {m.f1_score:>9.2f}% | {m.true_positives:>4} | {m.false_positives:>4} | {m.false_negatives:>4}"
            )

        header_col = "True / Pred"
        lines.extend([
            "",
            "--- CONFUSION MATRIX (Rows: True, Columns: Predicted) ---",
            f"{header_col:<12} | {'RM':<8} | {'CUSTOMER':<10} | {'UNKNOWN':<8}",
            "-" * 46,
        ])

        for t in ["RM", "CUSTOMER", "UNKNOWN"]:
            row = result.confusion_matrix.get(t, {})
            rm_val = row.get("RM", 0)
            cust_val = row.get("CUSTOMER", 0)
            unk_val = row.get("UNKNOWN", 0)
            lines.append(f"{t:<12} | {rm_val:>8} | {cust_val:>10} | {unk_val:>8}")

        lines.extend([
            "",
            "--- SPEAKER LEVEL BREAKDOWN ---",
        ])
        for det in result.speaker_details:
            match_str = "MATCH" if det["is_correct"] else "MISMATCH"
            rev_str = " [FLAGGED FOR REVIEW]" if det["requires_manual_review"] else ""
            lines.append(
                f"[{det['speaker_id']}]: Predicted={det['predicted_role']} | GroundTruth={det['true_role']} -> {match_str} (Conf: {det['confidence']}){rev_str}"
            )

        return "\n".join(lines)
