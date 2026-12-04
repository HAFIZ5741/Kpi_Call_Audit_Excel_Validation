"""
Manual Ground-Truth Evaluation Module for M4.5 Role Classification.

Evaluates M4.5 LLM speaker role predictions directly against auditor-verified
speaker-wise ground truth JSON (e.g. HDFC_FULL_500S_Speaker_manualveficationrole.json).

Core Evaluation Principles:
1. Speaker-level task: Avoids inflating sample size by treating conversational turns
   as independent speaker samples.
2. Segment-derived ground truth: Derives speaker-level ground truth from manually labeled
   turns, strictly normalizing roles ('RM', 'CUSTOMER').
3. UNKNOWN exclusion: Ignores UNKNOWN ground-truth segments (e.g. hallucinations,
   background noise, brief interjections) without penalizing the classifier.
4. Conflict resolution: If a speaker has conflicting non-UNKNOWN ground truth labels,
   flags the speaker for review and excludes them from accuracy scoring.
5. Unclassified tracking: Missing or UNKNOWN model predictions for verified speakers
   are reported separately as unclassified predictions.
6. Segment-level agreement: Evaluates turn-level agreement separately as secondary context.
7. Small sample warning: Emphasizes statistical limitations of evaluating on few speakers.
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("call_audit.classification.manual_evaluator")

SAMPLE_SIZE_WARNING = (
    "WARNING: Very Small Evaluation Sample (N={n_speakers} verified speakers).\n"
    "Results from this single recording cannot establish generalizable model accuracy\n"
    "or statistical significance. Cross-recording evaluation across diverse calls is required."
)


def normalize_role(role: Optional[str]) -> str:
    """Normalize various string representations of roles to canonical values."""
    if not role or not isinstance(role, str):
        return "UNKNOWN"
    r = role.strip().upper()
    if r in {"RM", "RELATIONSHIP_MANAGER", "EXECUTIVE", "AGENT"}:
        return "RM"
    if r in {"CUSTOMER", "CLIENT", "CALLER"}:
        return "CUSTOMER"
    return "UNKNOWN"


@dataclass
class SpeakerGroundTruth:
    speaker_id: str
    derived_role: str  # "RM", "CUSTOMER", "UNKNOWN", or "CONFLICT"
    total_segments: int = 0
    non_unknown_segments: int = 0
    unknown_segments: int = 0
    role_counts: Dict[str, int] = field(default_factory=dict)
    has_conflict: bool = False
    conflict_details: Optional[str] = None


@dataclass
class SpeakerEvaluationDetail:
    speaker_id: str
    ground_truth_role: str
    predicted_role: str
    is_correct: bool
    is_unclassified: bool
    confidence: Optional[str]
    requires_manual_review: Optional[bool]
    reasoning: Optional[str]
    evidence_count: int


@dataclass
class SegmentAgreementMetrics:
    total_segments: int = 0
    unknown_gt_segments_excluded: int = 0
    evaluated_segments: int = 0
    matching_segments: int = 0
    mismatching_segments: int = 0
    segment_agreement_percentage: float = 0.0
    mismatch_details: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ManualRoleEvaluationReport:
    evaluation_timestamp: str
    ground_truth_file: str
    prediction_file: str
    recording_id: str
    classification_model: str
    
    # Speaker-level metrics
    total_speakers_in_gt: int = 0
    verified_speakers_evaluated: int = 0
    unscored_conflicting_speakers: int = 0
    correct_speaker_classifications: int = 0
    incorrect_speaker_classifications: int = 0
    unclassified_predictions: int = 0
    speaker_accuracy_percentage: float = 0.0
    prediction_coverage_percentage: float = 0.0

    # Per-role metrics (RM, CUSTOMER)
    rm_precision: float = 0.0
    rm_recall: float = 0.0
    rm_f1: float = 0.0
    rm_tp: int = 0
    rm_fp: int = 0
    rm_fn: int = 0

    customer_precision: float = 0.0
    customer_recall: float = 0.0
    customer_f1: float = 0.0
    customer_tp: int = 0
    customer_fp: int = 0
    customer_fn: int = 0

    macro_f1: float = 0.0
    confusion_matrix: Dict[str, Dict[str, int]] = field(default_factory=dict)

    # Segment exclusions and agreement
    unknown_gt_segments_excluded: int = 0
    segment_agreement: Optional[SegmentAgreementMetrics] = None

    # Detailed per-speaker breakdown
    speaker_details: List[SpeakerEvaluationDetail] = field(default_factory=list)
    sample_size_warning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to JSON-serializable dictionary."""
        return asdict(self)


class ManualRoleEvaluator:
    """
    Evaluates role classification against manual ground truth JSON.
    """

    @classmethod
    def derive_ground_truth(cls, gt_data: Dict[str, Any]) -> Tuple[Dict[str, SpeakerGroundTruth], int]:
        """
        Derive verified speaker roles from ground-truth segments.

        Returns:
            Tuple of (dict of speaker_id -> SpeakerGroundTruth, total unknown segments excluded)
        """
        segments = gt_data.get("segments", [])
        speakers: Dict[str, SpeakerGroundTruth] = {}
        total_unknown_excluded = 0

        # Also register any speakers from speaker_stats if present
        for spk_stat in gt_data.get("speaker_stats", []):
            spk_id = spk_stat.get("speaker_id")
            if spk_id and spk_id not in speakers:
                speakers[spk_id] = SpeakerGroundTruth(speaker_id=spk_id, derived_role="UNKNOWN")

        for seg in segments:
            spk_id = seg.get("speaker_id")
            if not spk_id:
                continue

            if spk_id not in speakers:
                speakers[spk_id] = SpeakerGroundTruth(speaker_id=spk_id, derived_role="UNKNOWN")

            gt_spk = speakers[spk_id]
            gt_spk.total_segments += 1

            raw_role = seg.get("speaker_role")
            norm_role = normalize_role(raw_role)

            if norm_role == "UNKNOWN":
                gt_spk.unknown_segments += 1
                total_unknown_excluded += 1
            else:
                gt_spk.non_unknown_segments += 1
                gt_spk.role_counts[norm_role] = gt_spk.role_counts.get(norm_role, 0) + 1

        # Resolve ground truth role per speaker
        for spk_id, gt_spk in speakers.items():
            non_unk_roles = set(gt_spk.role_counts.keys())

            if len(non_unk_roles) == 0:
                gt_spk.derived_role = "UNKNOWN"
            elif len(non_unk_roles) == 1:
                gt_spk.derived_role = list(non_unk_roles)[0]
            else:
                # Conflicting labels present in ground truth
                gt_spk.has_conflict = True
                gt_spk.derived_role = "CONFLICT"
                gt_spk.conflict_details = (
                    f"Conflicting non-UNKNOWN ground-truth roles detected: {dict(gt_spk.role_counts)}"
                )
                logger.warning("Speaker %s has conflicting ground truth: %s", spk_id, gt_spk.conflict_details)

        return speakers, total_unknown_excluded

    @classmethod
    def evaluate(
        cls,
        ground_truth_path: Path,
        prediction_path: Path,
    ) -> ManualRoleEvaluationReport:
        """
        Execute full role evaluation comparing prediction JSON with manual ground truth JSON.
        """
        with open(ground_truth_path, "r", encoding="utf-8") as f:
            gt_data = json.load(f)

        with open(prediction_path, "r", encoding="utf-8") as f:
            pred_data = json.load(f)

        recording_id = pred_data.get("recording_id") or gt_data.get("recording_id") or "UNKNOWN"
        model_name = pred_data.get("classification_model") or "UNKNOWN"

        # 1. Derive Ground Truth
        gt_speakers, unk_segments_excluded = cls.derive_ground_truth(gt_data)

        # 2. Extract Predictions
        pred_roles_by_spk: Dict[str, Dict[str, Any]] = {}
        for item in pred_data.get("speaker_roles", []):
            spk_id = item.get("speaker_id")
            if spk_id:
                pred_roles_by_spk[spk_id] = item

        # 3. Calculate Speaker-Level Metrics
        verified_speakers: List[str] = []
        conflicting_speakers: List[str] = []
        speaker_details: List[SpeakerEvaluationDetail] = []

        for spk_id, gt_spk in gt_speakers.items():
            if gt_spk.has_conflict:
                conflicting_speakers.append(spk_id)
                continue
            if gt_spk.derived_role in {"RM", "CUSTOMER"}:
                verified_speakers.append(spk_id)

        all_labels = ["RM", "CUSTOMER", "UNCLASSIFIED"]
        confusion_matrix: Dict[str, Dict[str, int]] = {
            t: {p: 0 for p in all_labels} for t in ["RM", "CUSTOMER"]
        }

        correct_count = 0
        incorrect_count = 0
        unclassified_count = 0

        # Stats for precision/recall
        rm_tp = rm_fp = rm_fn = 0
        cust_tp = cust_fp = cust_fn = 0

        for spk_id in verified_speakers:
            gt_role = gt_speakers[spk_id].derived_role
            pred_entry = pred_roles_by_spk.get(spk_id, {})
            raw_pred_role = pred_entry.get("role")
            pred_role = normalize_role(raw_pred_role)

            confidence = pred_entry.get("confidence_level")
            requires_review = pred_entry.get("requires_manual_review")
            reasoning = pred_entry.get("reasoning")
            evidence = pred_entry.get("evidence", [])
            evidence_count = len(evidence) if isinstance(evidence, list) else 0

            is_unclass = (pred_role == "UNKNOWN" or spk_id not in pred_roles_by_spk)
            is_match = (pred_role == gt_role and not is_unclass)

            if is_unclass:
                unclassified_count += 1
                confusion_matrix[gt_role]["UNCLASSIFIED"] += 1
                # Unclassified prediction is a False Negative for the true role
                if gt_role == "RM":
                    rm_fn += 1
                elif gt_role == "CUSTOMER":
                    cust_fn += 1
            else:
                confusion_matrix[gt_role][pred_role] += 1
                if is_match:
                    correct_count += 1
                    if gt_role == "RM":
                        rm_tp += 1
                    elif gt_role == "CUSTOMER":
                        cust_tp += 1
                else:
                    incorrect_count += 1
                    if gt_role == "RM" and pred_role == "CUSTOMER":
                        rm_fn += 1
                        cust_fp += 1
                    elif gt_role == "CUSTOMER" and pred_role == "RM":
                        cust_fn += 1
                        rm_fp += 1

            speaker_details.append(
                SpeakerEvaluationDetail(
                    speaker_id=spk_id,
                    ground_truth_role=gt_role,
                    predicted_role=pred_role if not is_unclass else "UNCLASSIFIED (UNKNOWN/MISSING)",
                    is_correct=is_match,
                    is_unclassified=is_unclass,
                    confidence=confidence,
                    requires_manual_review=requires_review,
                    reasoning=reasoning,
                    evidence_count=evidence_count,
                )
            )

        n_verified = len(verified_speakers)
        accuracy = round((correct_count / n_verified) * 100.0, 2) if n_verified > 0 else 0.0
        coverage = round(((n_verified - unclassified_count) / n_verified) * 100.0, 2) if n_verified > 0 else 0.0

        # Precision, Recall, F1 for RM
        rm_prec = rm_tp / (rm_tp + rm_fp) if (rm_tp + rm_fp) > 0 else 0.0
        rm_rec = rm_tp / (rm_tp + rm_fn) if (rm_tp + rm_fn) > 0 else 0.0
        rm_f1 = (2 * rm_prec * rm_rec) / (rm_prec + rm_rec) if (rm_prec + rm_rec) > 0 else 0.0

        # Precision, Recall, F1 for Customer
        cust_prec = cust_tp / (cust_tp + cust_fp) if (cust_tp + cust_fp) > 0 else 0.0
        cust_rec = cust_tp / (cust_tp + cust_fn) if (cust_tp + cust_fn) > 0 else 0.0
        cust_f1 = (2 * cust_prec * cust_rec) / (cust_prec + cust_rec) if (cust_prec + cust_rec) > 0 else 0.0

        macro_f1 = round(((rm_f1 + cust_f1) / 2.0) * 100.0, 2)

        # 4. Segment-Level Agreement (Secondary Context)
        seg_metrics = cls._calculate_segment_agreement(gt_data, pred_data)

        # Warning
        warning_msg = SAMPLE_SIZE_WARNING.format(n_speakers=n_verified)

        report = ManualRoleEvaluationReport(
            evaluation_timestamp=datetime.now(timezone.utc).isoformat(),
            ground_truth_file=str(ground_truth_path),
            prediction_file=str(prediction_path),
            recording_id=recording_id,
            classification_model=model_name,
            total_speakers_in_gt=len(gt_speakers),
            verified_speakers_evaluated=n_verified,
            unscored_conflicting_speakers=len(conflicting_speakers),
            correct_speaker_classifications=correct_count,
            incorrect_speaker_classifications=incorrect_count,
            unclassified_predictions=unclassified_count,
            speaker_accuracy_percentage=accuracy,
            prediction_coverage_percentage=coverage,
            rm_precision=round(rm_prec * 100.0, 2),
            rm_recall=round(rm_rec * 100.0, 2),
            rm_f1=round(rm_f1 * 100.0, 2),
            rm_tp=rm_tp,
            rm_fp=rm_fp,
            rm_fn=rm_fn,
            customer_precision=round(cust_prec * 100.0, 2),
            customer_recall=round(cust_rec * 100.0, 2),
            customer_f1=round(cust_f1 * 100.0, 2),
            customer_tp=cust_tp,
            customer_fp=cust_fp,
            customer_fn=cust_fn,
            macro_f1=macro_f1,
            confusion_matrix=confusion_matrix,
            unknown_gt_segments_excluded=unk_segments_excluded,
            segment_agreement=seg_metrics,
            speaker_details=speaker_details,
            sample_size_warning=warning_msg,
        )

        return report

    @classmethod
    def _calculate_segment_agreement(
        cls,
        gt_data: Dict[str, Any],
        pred_data: Dict[str, Any],
    ) -> Optional[SegmentAgreementMetrics]:
        """Compute segment-level agreement between GT and prediction."""
        gt_segments = gt_data.get("segments", [])
        pred_segments = pred_data.get("segments", [])

        if not gt_segments or not pred_segments:
            return None

        pred_by_id = {s.get("segment_id"): s for s in pred_segments if "segment_id" in s}

        total_segs = len(gt_segments)
        unk_excluded = 0
        matching = 0
        mismatching = 0
        mismatches: List[Dict[str, Any]] = []

        for seg in gt_segments:
            seg_id = seg.get("segment_id")
            raw_gt_role = seg.get("speaker_role")
            norm_gt_role = normalize_role(raw_gt_role)

            if norm_gt_role == "UNKNOWN":
                unk_excluded += 1
                continue

            pred_seg = pred_by_id.get(seg_id)
            if not pred_seg:
                mismatching += 1
                mismatches.append({
                    "segment_id": seg_id,
                    "gt_role": norm_gt_role,
                    "pred_role": "MISSING",
                    "gt_speaker": seg.get("speaker_id"),
                    "pred_speaker": "MISSING",
                    "text": seg.get("text", "")[:60],
                })
                continue

            norm_pred_role = normalize_role(pred_seg.get("speaker_role"))
            if norm_pred_role == norm_gt_role:
                matching += 1
            else:
                mismatching += 1
                mismatches.append({
                    "segment_id": seg_id,
                    "gt_role": norm_gt_role,
                    "pred_role": norm_pred_role,
                    "gt_speaker": seg.get("speaker_id"),
                    "pred_speaker": pred_seg.get("speaker_id"),
                    "text": seg.get("text", "")[:60],
                })

        evaluated = matching + mismatching
        pct = round((matching / evaluated) * 100.0, 2) if evaluated > 0 else 0.0

        return SegmentAgreementMetrics(
            total_segments=total_segs,
            unknown_gt_segments_excluded=unk_excluded,
            evaluated_segments=evaluated,
            matching_segments=matching,
            mismatching_segments=mismatching,
            segment_agreement_percentage=pct,
            mismatch_details=mismatches,
        )

    @classmethod
    def format_text_report(cls, report: ManualRoleEvaluationReport) -> str:
        """Render human-readable formatted TXT evaluation report."""
        col_header = "True / Pred"
        lines = [
            "=" * 70,
            "M4.5 SPEAKER ROLE CLASSIFICATION - MANUAL GROUND-TRUTH EVALUATION",
            "=" * 70,
            f"Recording ID:         {report.recording_id}",
            f"Classification Model: {report.classification_model}",
            f"Evaluation Time:      {report.evaluation_timestamp}",
            f"Ground Truth File:    {report.ground_truth_file}",
            f"Prediction File:      {report.prediction_file}",
            "",
            "!" * 70,
            report.sample_size_warning,
            "!" * 70,
            "",
            "--- 1. SPEAKER-LEVEL EVALUATION SUMMARY ---",
            f"Total Speakers in Ground Truth:    {report.total_speakers_in_gt}",
            f"Verified Speakers Evaluated:       {report.verified_speakers_evaluated}",
            f"Conflicting / Unscored Speakers:   {report.unscored_conflicting_speakers}",
            f"Correct Classifications:          {report.correct_speaker_classifications}",
            f"Incorrect Classifications:        {report.incorrect_speaker_classifications}",
            f"Unclassified Predictions:         {report.unclassified_predictions}",
            f"Speaker Classification Accuracy:  {report.speaker_accuracy_percentage:.2f}%",
            f"Prediction Coverage:              {report.prediction_coverage_percentage:.2f}%",
            f"Macro F1 Score:                   {report.macro_f1:.2f}%",
            "",
            "--- 2. PER-ROLE PERFORMANCE ---",
            f"{'Role':<12} | {'Precision':<10} | {'Recall':<10} | {'F1 Score':<10} | {'TP':<4} | {'FP':<4} | {'FN':<4}",
            "-" * 68,
            f"{'RM':<12} | {report.rm_precision:>9.2f}% | {report.rm_recall:>9.2f}% | {report.rm_f1:>9.2f}% | {report.rm_tp:>4} | {report.rm_fp:>4} | {report.rm_fn:>4}",
            f"{'CUSTOMER':<12} | {report.customer_precision:>9.2f}% | {report.customer_recall:>9.2f}% | {report.customer_f1:>9.2f}% | {report.customer_tp:>4} | {report.customer_fp:>4} | {report.customer_fn:>4}",
            "",
            "--- 3. CONFUSION MATRIX (Rows: True Role, Columns: Predicted Role) ---",
            f"{col_header:<14} | {'RM':<8} | {'CUSTOMER':<10} | {'UNCLASSIFIED':<12}",
            "-" * 52,
        ]

        for t in ["RM", "CUSTOMER"]:
            row = report.confusion_matrix.get(t, {})
            rm_val = row.get("RM", 0)
            cust_val = row.get("CUSTOMER", 0)
            uncl_val = row.get("UNCLASSIFIED", 0)
            lines.append(f"{t:<14} | {rm_val:>8} | {cust_val:>10} | {uncl_val:>12}")

        lines.extend([
            "",
            "--- 4. PER-SPEAKER DETAIL BREAKDOWN ---",
        ])
        for det in report.speaker_details:
            match_str = "MATCH" if det.is_correct else "MISMATCH"
            uncl_str = " [UNCLASSIFIED]" if det.is_unclassified else ""
            rev_str = " [MANUAL REVIEW FLAGGED]" if det.requires_manual_review else ""
            lines.extend([
                f"Speaker [{det.speaker_id}]:",
                f"  Verified GT Role: {det.ground_truth_role}",
                f"  Predicted Role:   {det.predicted_role} -> {match_str}{uncl_str}",
                f"  LLM Confidence:   {det.confidence or 'N/A'}{rev_str}",
                f"  Evidence Quotes:  {det.evidence_count} excerpt(s)",
                f"  Model Rationale:  {det.reasoning or 'None'}",
                "",
            ])

        if report.segment_agreement:
            sa = report.segment_agreement
            lines.extend([
                "--- 5. SEGMENT-LEVEL AGREEMENT (SECONDARY CONTEXT) ---",
                f"Total Audio Segments:              {sa.total_segments}",
                f"UNKNOWN GT Segments Excluded:      {sa.unknown_gt_segments_excluded} (hallucinations, noise, filler)",
                f"Evaluated Non-UNKNOWN Segments:    {sa.evaluated_segments}",
                f"Matching Segment Roles:            {sa.matching_segments} / {sa.evaluated_segments} ({sa.segment_agreement_percentage:.2f}%)",
                f"Mismatching Segment Roles:         {sa.mismatching_segments}",
            ])
            if sa.mismatch_details:
                lines.append("\n  Segment Mismatch Details (e.g. Diarizer Speaker Attribution Errors):")
                for m in sa.mismatch_details:
                    lines.append(
                        f"    - Seg #{m['segment_id']:03d}: GT={m['gt_role']} ({m['gt_speaker']}) vs Pred={m['pred_role']} ({m['pred_speaker']}) | \"{m['text']}\""
                    )
            lines.append("")

        lines.extend([
            "=" * 70,
            "END OF EVALUATION REPORT",
            "=" * 70,
        ])
        return "\n".join(lines)

    @classmethod
    def save_reports(
        cls,
        report: ManualRoleEvaluationReport,
        output_dir: Path,
    ) -> Tuple[Path, Path]:
        """Save both JSON and TXT reports to the destination directory."""
        output_dir.mkdir(parents=True, exist_ok=True)
        rec_id = report.recording_id or "evaluation"

        json_path = output_dir / f"{rec_id}_manual_role_evaluation.json"
        txt_path = output_dir / f"{rec_id}_manual_role_evaluation.txt"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)

        txt_content = cls.format_text_report(report)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(txt_content)

        logger.info("Saved evaluation reports:\n  JSON: %s\n  TXT:  %s", json_path, txt_path)
        return json_path, txt_path
