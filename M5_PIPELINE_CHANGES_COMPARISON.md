# M5 Pipeline Changes: Old Audio Pipeline vs. New Excel KPI Classification Pipeline

This document explains every change made to the codebase, compares the **old M5 audio/transcript pipeline** with the **new M5 Excel-to-LLM KPI classification pipeline**, and details the exact prompt differences.

---

## 1. Old Pipeline vs. New Pipeline

| Aspect | Old M5 Pipeline (Audio / Transcript Audit) | New M5 Pipeline (Excel KPI Classification) |
| :--- | :--- | :--- |
| **Status** | **Unchanged** (preserved as-is) | **Newly added** alongside the old pipeline |
| **Input** | Audio file / role-enriched diarized transcript JSON | `.xlsx` Excel file with `kpi_ai_justification` or `Redacted kpi_ai_justification` column |
| **Audio / STT / Diarization** | Yes (Audio preprocess → Diarization + STT → Role Classification → M5) | **None** (direct Excel text → LLM) |
| **KPI Policies Used** | 5 active policies in `app/kpi_validation/kpi_rules.py` (`ALL_M5_KPI_RULES`) | Same 5 active policies from `ALL_M5_KPI_RULES` (excludes historical `insurance_misselling`) |
| **Local LLM Client** | `M5QwenClient` + `M5Config` (`inkling-2-mini`) | Reuses `M5QwenClient` + `M5Config` (`inkling-2-mini`) |
| **Prompt Location** | `app/kpi_validation/prompt_builder.py` (untouched) | `app/kpi_validation/excel_classifier.py` (`build_classification_system_prompt`, `build_classification_user_prompt`) |
| **Output Type** | Compliance verdicts (`CONFIRMED_VIOLATION`, `COMPLIANT`, `NOT_APPLICABLE`, `FALSE_POSITIVE`, `INSUFFICIENT_EVIDENCE`) + segment citations | **Category classification only** (no KPI Yes/No or violation decisions) |
| **Output Format** | JSON (`M5ValidationResult`) + consolidated `Call_Audit_Report.xlsx` | New `.xlsx` (`KPI_Classification` sheet) preserving all original columns + 6 appended columns |
| **CLI Entrypoint** | `scripts/validate_kpis_m5.py` | `scripts/classify_excel_kpis.py` |
| **API Router** | `app/api/audits.py` (`/api/audits/...`) | `app/api/kpi_classification.py` (`/api/kpi-classification/...`) |
| **Frontend View** | `Overview`, `Recordings`, `Reports`, `Architecture` | Added `Excel KPIs` tab (`frontend/src/ExcelClassification.jsx`) |

---

## 2. Prompt Changes (Old vs. New)

### Important: `app/kpi_validation/prompt_builder.py` Was NOT Modified
The existing M5 prompt in `app/kpi_validation/prompt_builder.py` (`SYSTEM_PROMPT`, `FACT_SYSTEM_PROMPT`, `build_full_conversation_user_prompt`, etc.) is **100% unchanged** so audio call audits continue working identically.

### New Prompt in `app/kpi_validation/excel_classifier.py`
A dedicated classification prompt was created in `build_classification_system_prompt()` and `build_classification_user_prompt()`:

1. **Role & Goal:**
   - **Old (`prompt_builder.py`):** *"senior compliance auditor for HDFC Securities conducting regulatory call audit validations"* → outputs 5-state compliance verdicts per KPI with transcript `segment_id` citations.
   - **New (`excel_classifier.py`):** *"financial compliance KPI classification assistant"* → classifies a single `kpi_ai_justification` into all applicable KPI categories. Explicitly forbids generating KPI Yes/No results, compliance verdicts, or violation decisions.

2. **Policy Loading:**
   - Dynamically formats all 5 rules from `ALL_M5_KPI_RULES` in `app/kpi_validation/kpi_rules.py` using `_format_rule_for_classification()`:
     - `core_objective`
     - `violation_criteria` (Applicable Indicators / Conditions)
     - `compliant_criteria` (Compliant / Non-Violation Contexts / Exceptions)
     - `negative_constraints` (Negative Constraints / Safeguards)
   - Does **not** include `insurance_misselling` and does **not** invent rules for unconfigured categories (`Unregistered Client Communication`, `Research Integrity`).

3. **Category & Fallback Rules:**
   - Allowed `identified_categories`:
     - `Brokerage Reduction`
     - `Unauthorized Access`
     - `Unauthorized Trading`
     - `Financial Misconduct`
     - `Insider Trading`
     - `OTHER` (when none of the 5 apply)
     - `INSUFFICIENT_INFORMATION` (when evidence is insufficient)
   - Supports multiple categories per row.
   - Instructs the model to classify by context, not keywords alone, and use only the supplied justification without inventing evidence.
   - Flags `review_required: true` for ambiguous cases or topics outside the 5 configured policies.

4. **`suggested_category` Addition:**
   - When `identified_categories` is `["OTHER"]`: `inkling-2-mini` generates a free-text descriptive `suggested_category` for the actual topic/conduct and explains in `classification_reason` why it does not match the 5 active KPI policies.
   - When `identified_categories` is `["INSUFFICIENT_INFORMATION"]`: `inkling-2-mini` suggests the most likely related KPI category (or a descriptive category) in `suggested_category` and explains what evidence is missing in `classification_reason`.
   - When any of the 5 active KPI categories apply: `suggested_category` is `""`.

5. **Structured JSON Output Schema (`classification_output_schema()`):**
   ```json
   {
     "identified_categories": ["Brokerage Reduction"],
     "suggested_category": "",
     "classification_reason": "...",
     "evidence": ["..."],
     "confidence": "HIGH",
     "review_required": false
   }
   ```

---

## 3. File-by-File Breakdown of Every Code Change

### A. Created Files

1. **`app/kpi_validation/excel_classifier.py`** (Core pipeline module)
   - `load_and_validate_excel()`: Validates `.xlsx` file, checks `kpi_ai_justification` first and falls back to `Redacted kpi_ai_justification`, skips blank rows, preserves all original columns and rows, raises `ExcelInputError` on invalid/empty inputs.
   - `build_classification_system_prompt()` / `build_classification_user_prompt()` / `classification_output_schema()`: Builds prompt from the 5 active rules in `kpi_rules.py` and enforces JSON schema.
   - `validate_classification_response()`: Normalizes category names (`snake_case` and `Insider Trading / UPSI` → `Insider Trading`), drops redundant `OTHER` when active KPIs are present, clears `suggested_category` when active KPIs match, validates `confidence` (`HIGH`/`MEDIUM`/`LOW`), and flags invalid/unrecognized outputs with `review_required=True`.
   - `ExcelKPIClassifier`: Calls `M5QwenClient.complete()` per row; skips LLM on empty rows (`INSUFFICIENT_INFORMATION`, `Missing Justification`, `review_required=True`); isolates `M5LLMError`/runtime failures per row (`Manual Review Required`, `review_required=True`) without crashing the batch.
   - `write_classified_workbook()`: Preserves all original headers/rows and appends `identified_categories`, `classification_reason`, `evidence`, `confidence`, `review_required`, `suggested_category`. Highlights `review_required=True` cells in amber and falls back to a timestamped `.xlsx` filename if the target file is locked (`PermissionError`).

2. **`app/api/kpi_classification.py`** (FastAPI endpoints)
   - `POST /api/kpi-classification/upload`: Validates `.xlsx` and justification column, returns `filename` and `total_rows`, and queues background classification.
   - `GET /api/kpi-classification` & `GET /api/kpi-classification/{job_id}`: Returns job status and row progress.
   - `GET /api/kpi-classification/{job_id}/download`: Downloads `<stem>_classified.xlsx`.

3. **`scripts/classify_excel_kpis.py`** (CLI runner)
   - Accepts `--input` (`.xlsx` path), optional `--output`, and `-v` (verbose logging), and runs `ExcelKPIClassifier.classify_workbook()`.

4. **`frontend/src/ExcelClassification.jsx`** (React UI)
   - Provides `.xlsx` drag-and-drop/file picker, displays uploaded filename, `total_rows`, live row progress, and a download button for the classified Excel output.

5. **`tests/test_excel_kpi_classification.py`** (Automated tests)
   - Unit and FastAPI integration tests covering 5-policy prompt construction, `kpi_ai_justification` and `Redacted kpi_ai_justification` validation, invalid/empty/corrupt inputs, category normalization, `suggested_category`, LLM failure isolation, locked-file fallback, and API upload/download.

6. **`M5_EXCEL_KPI_CLASSIFICATION.md`** & **`M5_PIPELINE_CHANGES_COMPARISON.md`**
   - Documentation covering the pipeline workflow and code changes.

### B. Modified Files

1. **`app/main.py`**
   - Imported `kpi_classification_router` from `app.api.kpi_classification` and registered it via `application.include_router(kpi_classification_router)`.

2. **`frontend/src/App.jsx`**
   - Imported `ExcelClassification` and added the `Excel KPIs` navigation tab and route.

### C. Existing Files Kept Untouched
- `app/kpi_validation/kpi_rules.py`
- `app/kpi_validation/prompt_builder.py`
- `app/kpi_validation/validator.py`
- `app/kpi_validation/llm_client.py`
- `app/kpi_validation/config.py`
- `app/api/audits.py`
- `app/reporting/excel_reporter.py`
- `scripts/validate_kpis_m5.py`
