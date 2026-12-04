"""
M5 Excel KPI Category Classification Service.

Classifies AI-generated call justifications (`kpi_ai_justification` column)
from an uploaded Excel (.xlsx) workbook against the 5 active M5 KPI policies
defined in ``app.kpi_validation.kpi_rules.ALL_M5_KPI_RULES`` using the local
``M5QwenClient``.

Only classifies KPI categories — never generates KPI Yes/No results, compliance
verdicts, or violation decisions.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.exceptions import InvalidFileException

from app.kpi_validation.config import M5Config, get_m5_config
from app.kpi_validation.kpi_rules import ALL_M5_KPI_RULES, KPIRuleDefinition
from app.kpi_validation.llm_client import M5LLMError, M5QwenClient

logger = logging.getLogger("call_audit.kpi_validation.excel_classifier")

REQUIRED_INPUT_COLUMN = "kpi_ai_justification"
SUPPORTED_INPUT_COLUMNS: Tuple[str, ...] = (
    "kpi_ai_justification",
    "Redacted kpi_ai_justification",
)

OUTPUT_APPEND_COLUMNS: Tuple[str, ...] = (
    "identified_categories",
    "classification_reason",
    "evidence",
    "confidence",
    "review_required",
    "suggested_category",
)

ALLOWED_CONFIDENCE_LEVELS = frozenset({"HIGH", "MEDIUM", "LOW"})

SPECIAL_CATEGORIES = frozenset({"OTHER", "INSUFFICIENT_INFORMATION"})

# Map active rule identifiers / display titles to clean canonical category names.
_RULE_CANONICAL_NAMES: Dict[str, str] = {
    "brokerage_reduction": "Brokerage Reduction",
    "unauthorized_access": "Unauthorized Access",
    "unauthorized_trading": "Unauthorized Trading",
    "financial_misconduct": "Financial Misconduct",
    "insider_trading": "Insider Trading",
}

ACTIVE_CATEGORY_NAMES: Tuple[str, ...] = tuple(
    _RULE_CANONICAL_NAMES[rule.kpi_name] for rule in ALL_M5_KPI_RULES
)

_CATEGORY_LOOKUP: Dict[str, str] = {}
for _rule in ALL_M5_KPI_RULES:
    _canonical = _RULE_CANONICAL_NAMES[_rule.kpi_name]
    _CATEGORY_LOOKUP[_canonical.lower()] = _canonical
    _CATEGORY_LOOKUP[_rule.kpi_name.lower()] = _canonical
    _CATEGORY_LOOKUP[_rule.display_title.lower()] = _canonical
_CATEGORY_LOOKUP["insider trading / upsi"] = "Insider Trading"
_CATEGORY_LOOKUP["other"] = "OTHER"
_CATEGORY_LOOKUP["insufficient_information"] = "INSUFFICIENT_INFORMATION"
_CATEGORY_LOOKUP["insufficient information"] = "INSUFFICIENT_INFORMATION"


class ExcelInputError(ValueError):
    """Raised when the uploaded Excel file is invalid or missing required data."""


@dataclass
class ExcelSheetData:
    """Validated Excel sheet contents preserving all original headers and rows."""

    headers: List[str]
    rows: List[List[Any]]
    justification_col_index: int

    @property
    def total_rows(self) -> int:
        return len(self.rows)


@dataclass
class RowClassificationResult:
    """Validated KPI category classification for a single Excel row."""

    identified_categories: List[str]
    classification_reason: str
    evidence: List[str]
    confidence: str
    review_required: bool
    suggested_category: str = ""
    failed: bool = False
    latency_seconds: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    error: Optional[str] = None


def load_and_validate_excel(file_path: Path) -> ExcelSheetData:
    """Load an .xlsx file, validate ``kpi_ai_justification``, and preserve all rows."""
    if not file_path.is_file():
        raise ExcelInputError(f"Excel file not found: {file_path}")
    if file_path.suffix.lower() != ".xlsx":
        raise ExcelInputError("Invalid file format. Only .xlsx Excel files are supported.")

    try:
        wb = load_workbook(filename=file_path, read_only=True, data_only=True)
    except (InvalidFileException, Exception) as exc:
        raise ExcelInputError(f"Unable to read Excel workbook: {exc}") from exc

    try:
        ws = wb.active
        if ws is None:
            raise ExcelInputError("Excel workbook has no active worksheet.")

        rows_iter = ws.iter_rows(values_only=True)
        try:
            raw_headers = next(rows_iter)
        except StopIteration:
            raise ExcelInputError("Excel worksheet is empty.") from None

        headers = [str(h).strip() if h is not None else "" for h in raw_headers]
        while headers and headers[-1] == "":
            headers.pop()

        if not headers:
            raise ExcelInputError("Excel worksheet has an empty header row.")

        col_idx: Optional[int] = None
        for candidate in SUPPORTED_INPUT_COLUMNS:
            if candidate in headers:
                col_idx = headers.index(candidate)
                break
        if col_idx is None:
            raise ExcelInputError(
                f"Missing required column '{REQUIRED_INPUT_COLUMN}' "
                f"(or 'Redacted kpi_ai_justification') in Excel file."
            )
        num_cols = len(headers)
        data_rows: List[List[Any]] = []
        for raw_row in rows_iter:
            row_vals = list(raw_row[:num_cols])
            if len(row_vals) < num_cols:
                row_vals.extend([None] * (num_cols - len(row_vals)))
            if all(v is None or (isinstance(v, str) and not v.strip()) for v in row_vals):
                continue
            data_rows.append(row_vals)

        if not data_rows:
            raise ExcelInputError("Excel file contains no data rows.")

        return ExcelSheetData(
            headers=headers,
            rows=data_rows,
            justification_col_index=col_idx,
        )
    finally:
        wb.close()


def _format_rule_for_classification(rule: KPIRuleDefinition) -> str:
    """Format a KPIRuleDefinition using only its actual policy fields."""
    canonical = _RULE_CANONICAL_NAMES[rule.kpi_name]
    lines = [
        f"### Category: {canonical}",
        f"Objective: {rule.core_objective}",
        "Applicable Indicators / Conditions:",
        *[f"- {item}" for item in rule.violation_criteria],
        "Compliant / Non-Violation Contexts (Exceptions):",
        *[f"- {item}" for item in rule.compliant_criteria],
        "Negative Constraints / Safeguards:",
        *[f"- {item}" for item in rule.negative_constraints],
    ]
    return "\n".join(lines)


def build_classification_system_prompt(
    rules: Sequence[KPIRuleDefinition] = ALL_M5_KPI_RULES,
) -> str:
    """Build the system prompt using the 5 active KPI policy definitions."""
    policy_blocks = "\n\n".join(_format_rule_for_classification(r) for r in rules)
    categories_list = "\n".join(
        f"{idx}. {_RULE_CANONICAL_NAMES[r.kpi_name]}"
        for idx, r in enumerate(rules, start=1)
    )
    return f"""Act as a financial compliance KPI classification assistant.

Your task is to classify an AI-generated call justification (`kpi_ai_justification`) into all applicable KPI categories from the 5 active policy definitions below.

Allowed category names:
{categories_list}
- OTHER (use only when none of the 5 categories apply)
- INSUFFICIENT_INFORMATION (use only when the justification lacks enough detail to classify reliably)

==================================================
ACTIVE KPI POLICY DEFINITIONS
==================================================

{policy_blocks}

==================================================
CLASSIFICATION INSTRUCTIONS
==================================================
- Compare the justification against all 5 KPI definitions above.
- Identify ALL applicable categories (multiple categories per row are supported).
- Classify based on context and meaning, not keywords alone.
- Use ONLY the supplied justification. Do NOT invent evidence or facts.
- Return ["OTHER"] if no category applies.
- Return ["INSUFFICIENT_INFORMATION"] if evidence is insufficient.
- When returning ["OTHER"]:
  * In "suggested_category", provide a meaningful, descriptive category name for the actual topic or conduct in the justification (you may generate any appropriate descriptive name; do not restrict to fixed labels).
  * In "classification_reason", describe the actual topic/conduct and explain why it does not match any of the 5 active KPI policies.
- When returning ["INSUFFICIENT_INFORMATION"]:
  * In "suggested_category", identify the most likely related KPI category if possible, or provide a suitable descriptive category name.
  * In "classification_reason", explain what specific evidence or information is missing.
- When one or more of the 5 active KPI categories apply, set "suggested_category" to "" (empty string).
- If the justification potentially relates to an unconfigured area (such as unregistered client communication or research integrity) or is ambiguous, set "review_required": true.
- IMPORTANT: Only classify categories. Do NOT generate KPI Yes/No results, compliance verdicts, or violation decisions. Suggested categories are for identification and future policy review only, not compliance decisions.

Respond ONLY with valid JSON matching this exact structure:
{{
  "identified_categories": ["Brokerage Reduction"],
  "suggested_category": "",
  "classification_reason": "Concise explanation grounded only in the supplied justification.",
  "evidence": ["Exact phrase or clause from the supplied justification."],
  "confidence": "HIGH",
  "review_required": false
}}

Rules for fields:
- "identified_categories": non-empty array of allowed category strings.
- "suggested_category": descriptive category string when identified_categories is ["OTHER"] or ["INSUFFICIENT_INFORMATION"]; otherwise "".
- "classification_reason": concise string explaining why the categories apply (or why OTHER / INSUFFICIENT_INFORMATION was chosen, including missing evidence or why the 5 active policies do not match).
- "evidence": array of strings quoting or citing only from the supplied justification (empty array [] if none).
- "confidence": one of "HIGH", "MEDIUM", or "LOW".
- "review_required": boolean (true or false)."""


def build_classification_user_prompt(justification: str) -> str:
    """Build the user prompt containing only the supplied justification."""
    return f"kpi_ai_justification:\n{justification.strip()}"


def classification_output_schema() -> Dict[str, Any]:
    """JSON schema passed to vLLM structured_outputs for reliable formatting."""
    return {
        "type": "object",
        "properties": {
            "identified_categories": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
            },
            "suggested_category": {"type": "string"},
            "classification_reason": {"type": "string"},
            "evidence": {
                "type": "array",
                "items": {"type": "string"},
            },
            "confidence": {
                "type": "string",
                "enum": ["HIGH", "MEDIUM", "LOW"],
            },
            "review_required": {"type": "boolean"},
        },
        "required": [
            "identified_categories",
            "suggested_category",
            "classification_reason",
            "evidence",
            "confidence",
            "review_required",
        ],
        "additionalProperties": False,
    }


def validate_classification_response(
    parsed: Optional[Dict[str, Any]],
) -> RowClassificationResult:
    """Validate and normalize the LLM JSON response for a single row."""
    if not isinstance(parsed, dict):
        return RowClassificationResult(
            identified_categories=["INSUFFICIENT_INFORMATION"],
            classification_reason="Model returned invalid or empty JSON response.",
            evidence=[],
            confidence="LOW",
            review_required=True,
            suggested_category="Manual Review Required",
            failed=True,
        )

    raw_categories = parsed.get("identified_categories")
    if isinstance(raw_categories, str):
        raw_categories = [raw_categories]

    normalized_categories: List[str] = []
    invalid_categories: List[str] = []

    if isinstance(raw_categories, list):
        for item in raw_categories:
            if not isinstance(item, str):
                invalid_categories.append(str(item))
                continue
            key = item.strip().lower()
            mapped = _CATEGORY_LOOKUP.get(key)
            if mapped:
                if mapped not in normalized_categories:
                    normalized_categories.append(mapped)
            else:
                invalid_categories.append(item.strip())
    else:
        invalid_categories.append(str(raw_categories))

    # If specific KPI categories were identified alongside OTHER, drop redundant OTHER.
    specific = [c for c in normalized_categories if c not in SPECIAL_CATEGORIES]
    if specific:
        normalized_categories = specific

    review_required = parsed.get("review_required")
    if not isinstance(review_required, bool):
        review_required = True

    if invalid_categories or not normalized_categories:
        review_required = True
        if not normalized_categories:
            normalized_categories = ["INSUFFICIENT_INFORMATION"]

    if "INSUFFICIENT_INFORMATION" in normalized_categories:
        review_required = True

    reason = parsed.get("classification_reason")
    if not isinstance(reason, str) or not reason.strip():
        reason = "No classification reason provided by model."
        review_required = True
    else:
        reason = reason.strip()

    if invalid_categories:
        reason = f"{reason} [Unrecognized categories flagged for review: {', '.join(invalid_categories)}]"

    raw_evidence = parsed.get("evidence")
    if isinstance(raw_evidence, str):
        evidence = [raw_evidence.strip()] if raw_evidence.strip() else []
    elif isinstance(raw_evidence, list):
        evidence = [str(e).strip() for e in raw_evidence if e is not None and str(e).strip()]
    else:
        evidence = []

    raw_confidence = parsed.get("confidence")
    confidence = raw_confidence.strip().upper() if isinstance(raw_confidence, str) else "LOW"
    if confidence not in ALLOWED_CONFIDENCE_LEVELS:
        confidence = "LOW"
        review_required = True

    raw_suggested = parsed.get("suggested_category")
    suggested_category = raw_suggested.strip() if isinstance(raw_suggested, str) else ""
    if not any(cat in SPECIAL_CATEGORIES for cat in normalized_categories):
        suggested_category = ""
    elif not suggested_category and invalid_categories:
        suggested_category = ", ".join(invalid_categories)

    return RowClassificationResult(
        identified_categories=normalized_categories,
        classification_reason=reason,
        evidence=evidence,
        confidence=confidence,
        review_required=review_required,
        suggested_category=suggested_category,
        failed=False,
    )


def write_classified_workbook(
    sheet_data: ExcelSheetData,
    results: Sequence[RowClassificationResult],
    output_path: Path,
) -> Path:
    """Write original Excel columns plus the 5 classification columns to output_path."""
    if len(results) != len(sheet_data.rows):
        raise ValueError(
            f"Row count mismatch: {len(sheet_data.rows)} input rows vs {len(results)} results."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "KPI_Classification"

    all_headers = list(sheet_data.headers) + list(OUTPUT_APPEND_COLUMNS)
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=10, color="000000")
    review_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    thin_side = Side(border_style="thin", color="D9D9D9")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    for col_idx, header in enumerate(all_headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = cell_border

    for row_idx, (orig_row, res) in enumerate(zip(sheet_data.rows, results), start=2):
        appended = [
            ", ".join(res.identified_categories),
            res.classification_reason,
            " | ".join(res.evidence),
            res.confidence,
            res.review_required,
            res.suggested_category,
        ]
        full_row = list(orig_row) + appended
        for col_idx, value in enumerate(full_row, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.font = data_font
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = cell_border
            if res.review_required and col_idx > len(sheet_data.headers):
                cell.fill = review_fill

    for col_idx, header in enumerate(all_headers, start=1):
        col_letter = get_column_letter(col_idx)
        if header in (*SUPPORTED_INPUT_COLUMNS, "classification_reason", "evidence"):
            ws.column_dimensions[col_letter].width = 48
        elif header in ("identified_categories", "suggested_category"):
            ws.column_dimensions[col_letter].width = 32
        else:
            ws.column_dimensions[col_letter].width = max(len(header) + 6, 16)

    ws.freeze_panes = "A2"
    temp_path = output_path.with_name(output_path.name + ".tmp")
    wb.save(temp_path)
    try:
        temp_path.replace(output_path)
        return output_path
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_path = output_path.with_name(f"{output_path.stem}_{stamp}{output_path.suffix}")
        temp_path.replace(fallback_path)
        logger.warning(
            "Target file %s is locked/in use; saved classified workbook to %s instead.",
            output_path,
            fallback_path,
        )
        return fallback_path


class ExcelKPIClassifier:
    """Orchestrates Excel -> Policy Load -> Local LLM -> JSON Validation -> Excel Output."""

    def __init__(
        self,
        config: Optional[M5Config] = None,
        llm_client: Optional[M5QwenClient] = None,
    ):
        self.config = config or get_m5_config()
        self.llm_client = llm_client or M5QwenClient(self.config)
        self.system_prompt = build_classification_system_prompt(ALL_M5_KPI_RULES)
        self.output_schema = classification_output_schema()

    def classify_justification(self, justification: Any) -> RowClassificationResult:
        """Classify a single row's kpi_ai_justification using the local LLM."""
        text = "" if justification is None else str(justification).strip()
        if not text:
            return RowClassificationResult(
                identified_categories=["INSUFFICIENT_INFORMATION"],
                classification_reason="Empty or missing kpi_ai_justification value; justification text is missing.",
                evidence=[],
                confidence="LOW",
                review_required=True,
                suggested_category="Missing Justification",
                failed=False,
            )

        user_prompt = build_classification_user_prompt(text)
        try:
            completion = self.llm_client.complete(
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
                max_tokens=min(self.config.max_generation_tokens, 4096),
                check_budget=True,
                output_schema=self.output_schema,
            )
            result = validate_classification_response(completion.parsed_json)
            meta = getattr(completion, "processing_metadata", None)
            if meta is not None:
                result.latency_seconds = getattr(meta, "request_latency_seconds", None)
                result.prompt_tokens = getattr(meta, "prompt_tokens", None)
                result.completion_tokens = getattr(meta, "completion_tokens", None)
                result.total_tokens = getattr(meta, "total_tokens", None)
                result.error = getattr(meta, "completion_parse_error_message", None) or getattr(
                    meta, "error_message", None
                )
            return result
        except M5LLMError as exc:
            logger.error("LLM error during row classification: %s", exc)
            return RowClassificationResult(
                identified_categories=["INSUFFICIENT_INFORMATION"],
                classification_reason=f"LLM API failure: {exc}",
                evidence=[],
                confidence="LOW",
                review_required=True,
                suggested_category="Manual Review Required",
                failed=True,
                error=str(exc),
            )
        except Exception as exc:
            logger.exception("Unexpected error during row classification: %s", exc)
            return RowClassificationResult(
                identified_categories=["INSUFFICIENT_INFORMATION"],
                classification_reason=f"Classification error: {exc}",
                evidence=[],
                confidence="LOW",
                review_required=True,
                suggested_category="Manual Review Required",
                failed=True,
                error=str(exc),
            )

    def classify_workbook(
        self,
        input_path: Path,
        output_path: Path,
        on_row_done: Optional[Callable[[int, int, RowClassificationResult], None]] = None,
    ) -> Tuple[ExcelSheetData, List[RowClassificationResult], Path]:
        """Run the full Excel-to-Excel KPI classification pipeline."""
        sheet_data = load_and_validate_excel(input_path)
        results: List[RowClassificationResult] = []
        total = sheet_data.total_rows

        for idx, row in enumerate(sheet_data.rows, start=1):
            justification = row[sheet_data.justification_col_index]
            result = self.classify_justification(justification)
            results.append(result)
            if on_row_done is not None:
                on_row_done(idx, total, result)

        written_path = write_classified_workbook(sheet_data, results, output_path)
        return sheet_data, results, written_path
