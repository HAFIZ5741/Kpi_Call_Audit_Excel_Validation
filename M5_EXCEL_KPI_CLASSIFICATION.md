# M5 Excel-to-LLM KPI Category Classification — End-to-End Guide

This document explains every stage of the M5 Excel-to-LLM KPI Category Classification pipeline added to the Call Audit Automation project.

---

## 1. Pipeline Overview

```mermaid
flowchart LR
    A["Input Excel (.xlsx)"] --> B["Input Validation<br/>(load_and_validate_excel)"]
    B --> C["Load 5 Active KPI Policies<br/>(kpi_rules.py)"]
    C --> D["Per-Row Local LLM Classification<br/>(M5QwenClient / inkling-2-mini)"]
    D --> E["JSON & Category Validation<br/>(validate_classification_response)"]
    E --> F["Output Excel (.xlsx)<br/>(write_classified_workbook)"]
```

**Core design principles:**
- **No audio processing:** No STT, diarization, or transcription is performed.
- **Category classification only:** Does **not** generate KPI Yes/No results, compliance verdicts, or violation decisions.
- **Original data preserved:** All input columns and rows are kept intact in the output workbook.
- **Existing audio workflow unchanged:** All existing M5 transcript validation and audio audit endpoints remain untouched.

---

## 2. Step-by-Step Process

### Step 1: Excel Input & Validation
**Module:** `app/kpi_validation/excel_classifier.py` (`load_and_validate_excel`)

1. Verifies the file exists and has a `.xlsx` extension.
2. Opens the workbook in read-only, data-only mode via `openpyxl.load_workbook(..., read_only=True, data_only=True)`.
3. Reads the header row from the active worksheet and trims trailing empty header cells.
4. Checks for the justification column in priority order (`SUPPORTED_INPUT_COLUMNS`):
   - First checks `kpi_ai_justification`
   - If not found, automatically falls back to `Redacted kpi_ai_justification`
5. Raises `ExcelInputError` if:
   - The file is corrupt or unreadable
   - Both supported column names are missing
   - The header row or data rows are empty
6. Skips completely blank rows while preserving all original column headers and row values in `ExcelSheetData`.

---

### Step 2: Loading KPI Policies
**Modules:** `app/kpi_validation/kpi_rules.py` (`ALL_M5_KPI_RULES`), `app/kpi_validation/excel_classifier.py` (`build_classification_system_prompt`)

1. Loads the **5 active M5 KPI policy definitions** directly from `ALL_M5_KPI_RULES`:
   - **Brokerage Reduction** (`brokerage_reduction`)
   - **Unauthorized Access** (`unauthorized_access`)
   - **Unauthorized Trading** (`unauthorized_trading`)
   - **Financial Misconduct** (`financial_misconduct`)
   - **Insider Trading** (`insider_trading`)
2. Excludes historical `insurance_misselling` and does not invent rules for unconfigured categories.
3. Formats each policy's actual `core_objective`, `violation_criteria`, `compliant_criteria` (exceptions), and `negative_constraints` into the system prompt.
4. Instructs the model to:
   - Compare the justification against all 5 KPI definitions
   - Support multiple categories per row
   - Classify by context, not keywords alone
   - Use only the supplied justification (no invented evidence)
   - Return `["OTHER"]` if no category applies
   - Return `["INSUFFICIENT_INFORMATION"]` if evidence is insufficient
   - Set `"review_required": true` for ambiguous cases or topics outside the 5 configured policies

---

### Step 3: Local LLM Classification (Per Row)
**Modules:** `app/kpi_validation/excel_classifier.py` (`ExcelKPIClassifier`), `app/kpi_validation/llm_client.py` (`M5QwenClient`), `app/kpi_validation/config.py` (`M5Config`)

1. Each row is processed **independently** in `ExcelKPIClassifier.classify_justification()`.
2. **Empty-row guard:** If a row's justification cell is empty or whitespace-only, the LLM is skipped and the row is recorded as:
   - `identified_categories`: `["INSUFFICIENT_INFORMATION"]`
   - `classification_reason`: `"Empty or missing kpi_ai_justification value."`
   - `evidence`: `[]`
   - `confidence`: `"LOW"`
   - `review_required`: `true`
3. **LLM request:** For non-empty rows, `M5QwenClient.complete()` sends the system prompt, user prompt (`kpi_ai_justification:\n<text>`), and `classification_output_schema()` (`structured_outputs`) to the configured local/on-prem endpoint:
   - **Model:** `LLM_MODEL` (default: `inkling-2-mini`)
   - **Endpoint:** `LLM_API_BASE_URL` (default: `http://122.170.2.205:7093`, `/v1/chat/completions`)
   - **Preflight token check:** Calls `POST /tokenize` against `max_prompt_budget` (`26,000`) and `context_limit` (`40,000`)
   - **Sampling:** `temperature=0.0`, `max_tokens=1024`

---

### Step 4: JSON Validation & Safe Error Handling
**Module:** `app/kpi_validation/excel_classifier.py` (`validate_classification_response`)

1. Validates that the parsed LLM output is a JSON object (`dict`).
2. Normalizes `identified_categories` against the 5 canonical category names plus `OTHER` and `INSUFFICIENT_INFORMATION` (accepting `snake_case` IDs and `Insider Trading / UPSI` -> `Insider Trading`).
3. If specific KPI categories are present alongside `OTHER`, redundant `OTHER` is removed.
4. Flags `review_required = True` whenever:
   - Any unrecognized category name is returned
   - `identified_categories` is empty or missing
   - `INSUFFICIENT_INFORMATION` is returned
   - `confidence` is not in `{"HIGH", "MEDIUM", "LOW"}`
   - `classification_reason` is empty
5. **Failure isolation:** If `M5LLMError` (timeout, connection error, HTTP error, invalid JSON) or any unexpected exception occurs on a row, that row is preserved for manual review (`identified_categories=["INSUFFICIENT_INFORMATION"]`, `confidence="LOW"`, `review_required=True`, error recorded in `classification_reason`) and processing continues to the next row.

---

### Step 5: Output Excel Generation
**Module:** `app/kpi_validation/excel_classifier.py` (`write_classified_workbook`)

1. Creates a new workbook (`KPI_Classification` sheet) without modifying the original input file.
2. Writes all original headers and row values unchanged.
3. Appends the 6 classification columns:
   - `identified_categories` (comma-separated string)
   - `classification_reason` (string)
   - `evidence` (`" | "`-joined excerpts from the justification)
   - `confidence` (`HIGH`, `MEDIUM`, or `LOW`)
   - `review_required` (`True` or `False`)
   - `suggested_category` (descriptive category suggested by `inkling-2-mini` when `identified_categories` is `OTHER` or `INSUFFICIENT_INFORMATION`; blank when one of the 5 active KPI policies applies)
4. Highlights classification cells in soft amber (`#FFF2CC`) when `review_required` is `True`, freezes the header row (`A2`), and writes atomically via a `.tmp` file before replacing the target path.

---

## 3. How to Run

### Option A: CLI (Recommended for Local Runs)
**Script:** `scripts/classify_excel_kpis.py`

```powershell
.venv\Scripts\python.exe scripts/classify_excel_kpis.py --input "C:\Users\Hafiz Mansuri\Documents\kpi data.xlsx"
```

- Optional `--output path\to\output.xlsx` (defaults to `<input_stem>_classified.xlsx` in the same folder as the input file).
- Optional `-v` for debug logging.

### Option B: FastAPI Backend + Swagger UI
**Router:** `app/api/kpi_classification.py` (registered in `app/main.py`)

Start the backend:
```powershell
.venv\Scripts\python.exe run.py
```

Available endpoints (also accessible at `http://127.0.0.1:8000/docs`):
- `POST /api/kpi-classification/upload` — Upload `.xlsx`, validate `kpi_ai_justification` / `Redacted kpi_ai_justification`, return `filename` and `total_rows`, and start background classification.
- `GET /api/kpi-classification` — List all classification jobs.
- `GET /api/kpi-classification/{job_id}` — Check job status, `processed_rows`, `total_rows`, and `review_required_count`.
- `GET /api/kpi-classification/{job_id}/download` — Download `<stem>_classified.xlsx`.

### Option C: React Frontend
**Components:** `frontend/src/ExcelClassification.jsx`, `frontend/src/App.jsx`

Start the frontend (requires Node.js):
```powershell
.\start_frontend.bat
```
Open `http://127.0.0.1:5173`, navigate to **Excel KPIs**, upload a `.xlsx` file, monitor row progress, and download the classified Excel report.

---

## 4. Automated Tests

**Test file:** `tests/test_excel_kpi_classification.py`

Run the tests:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_excel_kpi_classification.py -q
```

Covers:
- Prompt generation using only the 5 active KPI policies (excluding `insurance_misselling`)
- Input validation for `kpi_ai_justification`, `Redacted kpi_ai_justification`, missing columns, empty rows, and corrupt files
- Category normalization, multi-category support, `OTHER`, `INSUFFICIENT_INFORMATION`, and invalid-category flagging
- Preservation of original Excel columns, error/empty-row handling, and absence of `kpi_result` / Yes-No columns
- FastAPI upload validation, job polling, and Excel download endpoints
