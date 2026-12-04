# M5 Phase 2 evidence resolver investigation

## 1. Executive summary

**Verified.** In HDFC Call 4, both model quotes are genuine. The first cites #31 but occurs in #32; the second cites #43 but occurs in #45. All 71 segment IDs, speaker IDs and time boundaries agree across the saved diarization, speaker-wise transcription and role-enriched stages. M5 looks up each cited ID and checks only that turn. The parser correctly rejected both citations and downgraded unauthorized trading to INSUFFICIENT_EVIDENCE. The compliance question remains open.

**Likely.** Three of four claimed time endpoints reproduce the quote-bearing turns’ displayed clocks with the colon removed. The fourth resembles the boundary of an adjacent overlapping turn. The saved evidence establishes the numerical pattern. The unavailable raw completion and request preclude a definitive account of how the model selected those values.

**Recommendation.** Keep source location, reliability of speaker attribution, and substantive policy judgment separate. Search for every occurrence of the verbatim quote in the exact role transcript used for inference; record the model’s ID as a hint. A correct quote at a conflicting ID is valuable review evidence. Do not silently promote it to confirmed support. Start with a read-only offline comparison against saved results.

## 2. Execution flow and evidence sources

**Verified in current code.** Paths without another prefix in this table are under `app/kpi_validation/`.

| Stage | Entry points | Data contract relevant to attribution |
|---|---|---|
| M4 diarization and speech | `app/diarization/speaker_wise_transcriber.py::save_pure_diarization, SpeakerWiseTranscriber.process_recording` | Enumerates source turns from zero; saves turn boundaries in seconds and speaker IDs. Transcription adds text, clipping and overlap information. The speech turn and the padded audio clip can have different boundaries. |
| M4.5 role enrichment | `app/classification/role_classifier.py::RoleClassifier.classify_transcript`; `app/api/audits.py::run` | Copies each segment and assigns a role using its speaker ID. Dashboard worker passes the enriched JSON path to M5. The diarization-only JSON has no reference speech text. |
| Ingestion and diagnosis | `validator.py::FullConversationKPIValidator.validate_file, validate_transcript`; `transcript_loader.py::load_transcript`; `transcript_preprocessor.py::TranscriptPreprocessor.evaluate_quality` | Loader standardizes types, strips surrounding whitespace, normalizes roles, keeps input order and rounds source seconds to three decimals. Quality diagnostics count overlap, unknowns, empty turns and timing anomalies without editing turns. |
| Request | `prompt_builder.py::_format_policy, format_transcript_lines, build_full_conversation_user_prompt`; `llm_client.py::M5QwenClient.format_chatml, count_tokens_preflight, complete` | Renders one line per turn with padded ID, MM:SS.ss endpoints, speaker, role, overlap/status marker and text. Sends all four policies in one ChatML completion. No per-KPI chunk numbering. |
| Reply | `llm_client.py::M5QwenClient.extract_json_payload`; `validator.py:177,267` | Extracts a JSON object from first completion text; passes parsed data and the same standardized transcript to verification. Raw text is available on the completion object in memory. Successful canonical result serialization does not preserve the full original completion. |
| Decision | `response_parser.py::parse_and_verify_response, _process_evidence_list, _build_evidence_item, verify_quote`; `quality_gate.py::QualityGate.evaluate` | Indexes turns by ID, checks support and counter-evidence, normalizes verdict, applies safeguards, then quality gates and counts. |
| Storage and reporting | `schema.py::KPIEvidenceItem, KPIValidationResultItem, M5ValidationResult.save_json`; `validator.py:298`; `app/reporting/assessment.py::assess`; `app/reporting/excel_reporter.py::ExcelViolationReporter.extract_violation_rows`; `app/api/audits.py::project_job, download_stage_file, download_rows` | Writes validated JSON atomically. Phase 1 projects counts from saved verdicts; the dashboard summary has no independent evidence clock. The KPI artifact carries stored numeric intervals. Excel formats saved verified evidence to whole-second display intervals and excludes these two unverified quotes. The incident projects as unresolved, with 0 confirmed, 1 insufficient and review required. |

**Incident record.** For UUID `3a0b23c3-a03d-48ef-babc-c8cac3a8f014`, compare `output/diarized_transcripts/speaker_diarization/<UUID>.json`, `output/dashboard/<UUID>/transcript/<UUID>.json`, `output/dashboard/<UUID>/roles/<UUID>.json`, its `ai_role_classification` export, and `output/kpi_validation_m5/results/HDFC_Call4__<UUID>_m5_validation.json`. Direct comparison found identical text across both text-bearing stages and identical segment arrays in dashboard and exported role JSON. In `logs/app.log:5213–5218`, M5 reports 71 turns, 228.62 seconds, 9,855 preflight tokens within 26,000 budget, 806 completion tokens and the downgrade warning. The result identifies Qwen2.5-14B-Instruct, prompt 3.1.0 and full-conversation approach. `config.py::M5Config` supplies model settings, budget and generation limit. No evidence of client truncation for this request. A token count is not a byte-exact historical prompt capture.

## 3. Timestamp investigation

| Item | Cited source seconds | Quote-bearing source seconds | Display derived by prompt formatter | Model claim preserved in mismatch flags |
|---|---|---|---|---|
| #31 → #32 | 87.933–97.619 | 97.872–101.703 | 01:37.87–01:41.70 | 137.87–141.70 |
| #43 → #45 | 154.572–163.583 | 163.600–167.532 | 02:43.60–02:47.53 | 243.58–247.53 |

**Verified.** M4 and M4.5 have recording-relative numeric seconds. Prompt rendering uses division by 60 and two decimal places. Instructions request exact source fields and forbid fabricating timestamps; examples require numeric output. The model must supply the numeric fields although it sees display clocks. For an existing ID, the parser calls `float` on supplied endpoints and compares each with the cited turn using strict absolute difference greater than **1.0 second**. It performs no MM:SS parsing or correction. Missing/unparseable fields can escape comparison. It saves the cited turn’s seconds as primary start/end; model numbers are recoverable here from the diagnostic messages. Nonexistent-ID records have a separate fabricated-item branch that can retain model times.

**Inference.** Against the quote-bearing clocks the first claimed interval adds about 40 seconds, and the second about 80. Removing a colon turns one minute into a 100-unit digit position instead of 60. For #45 the model start is 243.58, not the 243.60 predicted from its own start; 163.583 is both #43’s end and #44’s start. Mixing that boundary into the quote is plausible but unproven. Both second-item model endpoints exceed the entire recording. One global offset, ordinary rounding or a seconds/milliseconds conversion fails to explain all four endpoints.

**Design implication.** Canonical source intervals already suffice. Drop required model time from a future claim contract. Continue checking any legacy time claim for diagnostics; do not use it to choose a match. Store three-decimal source seconds, validate finite values within known duration, and round only for display. Round total centiseconds before splitting minutes to handle carries. An excerpt has turn-level timing unless independent word alignment exists. Keep distinct intervals for disjoint, overlapping or multi-turn spans.

## 4. Segment and speaker attribution

**Verified.** IDs were 0–70 in the same order at all three incident stages. The prompt transforms presentation but prints each stored ID. The loader converts explicit IDs to integers; missing IDs fall back to sequence index. This is incident-specific consistency, not a guarantee for malformed/legacy transcripts. Duplicate IDs could overwrite one another in the parser’s dictionary. The LLM generates the ID field in its JSON; there is no application-level selection of the nearest quote or timestamp before the check.

| Stored model quote · full text | Exact occurrence | Attribution context |
|---|---|---|
| वो मेरा है ना तुमने ऐसे कैसे स्क्वेर ऑफ कर दिया अभी ना मुझे पता नहीं | Only #32, CUSTOMER / SPEAKER_01 | #31 is a different customer statement about being informed and deciding what to do. #32 overlaps RM #33. |
| मैम आप कर दिए आई वॉल कितना लॉस हुआ है अभी कितना लॉस हुआ था कितने लॉस | Only #45, CUSTOMER / SPEAKER_01 | #43 discusses wanting to hold long term. #45 overlaps RM #44 and #46. Asking about loss does not by itself establish who executed or authorized the trade. |

A literal substring scan also found only these respective turns. Error distances of +1 and +2 are inconsistent with one indexing offset. Both stored speaker mismatch flags are false; the cited and actual turns share the same speaker and role. Speaker agreement cannot catch this error. Because empty model speaker fields skip mismatch checks, the flags cannot recover the missing raw fields. Overlap affects attribution confidence; it is not proof that the words came from another speaker.

## 5–6. Verification and safeguard inventory

**Verified.** In `response_parser.py:47–125`, verification tests trimmed equality, NFC/lowercase/punctuation/whitespace normalization, normalized containment in either direction, then distinct-token intersection divided by the smaller set size (threshold 0.5). Both containment and token overlap can yield VERIFIED_PARTIAL. Matching only the cited turn explains how authentic quotes fail here. The reverse also matters: a model quote containing extra words or dropping a negation can pass a permissive partial comparison. Reusing that comparison as a global search acceptance rule would increase false association risk.

| Safeguard in current pipeline | Consequence to preserve |
|---|---|
| Missing/malformed item or ID; nonexistent integer ID | Missing ID can skip the claim; malformed ID can add a reason. A nonexistent ID yields INVALID_SEGMENT_ID. In a new contract retain invalid claims explicitly, and keep canonical fields empty. |
| Speaker ID/role, time and text checks | Nonempty supplied speaker ID is compared exactly and role case-insensitively. Disagreements flag review. Primary fields for known IDs use that source turn. Preserve original claims and distinguish source from diagnostic fields. |
| Confirmed with zero supporting items or no VERIFIED_EXACT/NORMALIZED/PARTIAL supporting quote (`response_parser.py:471–492`) | Downgrade to INSUFFICIENT_EVIDENCE and require review. Counter-evidence or a model confidence of 0.95 cannot satisfy supporting-evidence requirements. Neither missing nor ambiguous evidence should clear a suspected violation. |
| Empty/unparseable result, omitted KPI, false positive without external allegation | Existing fallback, normalization and allegation rules continue to own verdict semantics. A lexical resolver cannot set a verdict. |
| Global quality gates (`quality_gate.py:121–189`) | Empty transcript, high overlap, absent RM/two-party dialogue, timing anomalies, excess empty or unknown-role turns can require review. Incident overlap was 29/71 **turns**, 40.8%, above 40%. It is not a percentage of audio duration. |
| Item gates (`quality_gate.py:222–309`) | Preserve requested review, insufficient verdict, unverified/invalid quotes, speaker/time discrepancies, unknown role and overlap on still-confirmed supporting turns. Gates preserve verdicts. In the incident the all-unverified safeguard fired before the overlap gate. |
| Aggregation and storage | Count final verdicts, retain review and evidence issues. Keep original automated outcome and later reviewer disposition separately. Existing output-collision protection and atomic writes must continue. |

## 7–10. Proposed resolver, schema and review policy

**Proposed interface.** Build a read-only index once from the exact role JSON used for inference and its digest. Pass each model claim to a pure resolver with recording identity, claim ordinal, kind (support/counter), untouched model quote, optional ID hint, optional diagnostic metadata and policy version. Return all candidate occurrences with original offsets, source fields and decision reasons. No network, transcript mutation or verdict-setting method. Both exact full-turn and excerpt occurrences must be considered before declaring uniqueness.

For a later integration, validate response shape and preserve the model verdict/rationale first; resolve claims before the existing evidence safeguard, quality gates and aggregation. Require separately substantiated KPI elements (instrument, execution, executor and authority for this incident). A verified customer statement proves that the transcript contains the statement. Assessment of its meaning and any counter-evidence remains a policy decision.

| Strategy | Use | Failure boundary |
|---|---|---|
| Exact full turn / exact contiguous excerpt | Enumerate every in-turn occurrence, including repeats within one turn; retain original offsets and neighboring context. | One exact full turn may also be an excerpt spoken by someone else. No first-hit wins; no automatic acceptance of a generic “हाँ” even when unique. |
| Conservative normalization | NFC plus whitespace equivalence with mapping back to original text. Test token boundaries across Hindi, English, Hinglish and other scripts. | Preserve matras, nukta, negation, numbers, identifiers and ordering. Treat punctuation/case changes conservatively around prices, signs and abbreviations. Transliteration or ASR spelling changes are not safe automatic equivalences. |
| Partial text | Distinctive literal contiguous excerpt can be located mechanically. Inspect surrounding qualifiers before judging relevance. | Short assent, reordered words, reverse containment and bag-of-words overlap cannot establish source identity. |
| Multi-turn | Suggest separate ordered source spans with per-turn time, speaker and role. | Never manufacture one continuous quote or one speaker across turns. Preserve gaps, simultaneity and intervening speech. Require review. |
| Fuzzy retrieval | Optional suggestions only after exact/normalized search; display why a candidate was retrieved. | No similarity-score threshold proves evidence. Missing negation can reverse meaning. No suggestion is eligible for automatic confirmation. |
| Ambiguity, conflicting hint, no match | Rank candidates for reviewer navigation using method and local context; retain competitors, original hint and search completeness. | No match stays unresolved. Multiple occurrences remain ambiguous even if the hint selects one. An incorrect hint cannot change source metadata. A unique alternative with a contradictory hint remains pending. |
| Overlap/attribution | Record overlap partners and both source speaker and assigned role. Let reviewers play each interval with context. | Text provenance can be exact while acoustic attribution is uncertain. Escalate material overlap, unknown role and disagreement; preserve global quality review. |

**Illustrative shadow record. Proposed schema only.** The exact source string is repeated intentionally so the reviewer can compare what the model claimed with what was located. Candidate times are for navigation. Empty accepted IDs are deliberate.

```json
{
  "resolution_schema_version": 1,
  "resolver_policy_version": "shadow-1",
  "recording_id": "3a0b23c3-a03d-48ef-babc-c8cac3a8f014",
  "claim": {
    "kpi": "unauthorized_trading", "kind": "support", "ordinal": 0,
    "model_segment_hint": 31,
    "model_quote": "वो मेरा है ना तुमने ऐसे कैसे स्क्वेर ऑफ कर दिया अभी ना मुझे पता नहीं",
    "legacy_time_claim_seconds": [137.87, 141.70]
  },
  "match_method": "EXACT_FULL_TURN",
  "reliability": "EXACT_TEXT_OCCURRENCE",
  "resolution_status": "CONFLICTING_HINT",
  "integrity_status": "REVIEW_REQUIRED",
  "ambiguous_text_location": false,
  "candidate_count": 1,
  "candidates": [{
    "source_segment_ids": [32],
    "source_quote": "वो मेरा है ना तुमने ऐसे कैसे स्क्वेर ऑफ कर दिया अभी ना मुझे पता नहीं",
    "source_start_seconds": 97.872, "source_end_seconds": 101.703,
    "timing_precision": "TURN", "speaker_id": "SPEAKER_01", "role": "CUSTOMER",
    "overlap_with": [33]
  }],
  "resolved_segment_ids": [],
  "eligible_for_automatic_support": false,
  "review_reasons": ["HINT_DISAGREES", "OVERLAPPING_SPEECH"]
}
```

**Proposed persistence contract.** Include transcript SHA-256, immutable artifact reference, source segment key and half-open Unicode code-point offsets for each original slice. Preserve field presence, raw values and normalized view separately. Record exact/normalized occurrence counts, candidate ordering/reasons, truncation and adjudication history. Incomplete searches cannot establish uniqueness. Reliability classes describe observed match properties, not estimated probabilities. For future live collection, retain original completion bytes or an access-controlled immutable reference with digest and request/prompt version; the existing in-memory raw response is the capture point. Historical absence must be recorded as unavailable. Avoid putting customer dialogue into general logs.

## 11. Backward compatibility

Phase 3 should produce a versioned offline result beside an immutable reference to the original, in a separate evaluation destination. Existing M5 JSON, consumers, KPI verdict taxonomy, has_violations and Phase 1 reports can continue reading their original contract. For historical input, distinguish a stored model_generated_quote from a fallback exact_quote populated from source. Never infer a missing model claim or backfill historical raw completions. Legacy VERIFIED_PARTIAL retains its original meaning. A later production schema may add optional resolution records; unresolved candidates must not be forced into required scalar source ID/time fields in KPIEvidenceItem. Never substitute candidate IDs into legacy verified evidence.

## 12. Local evaluation material and test plan

**Observed controls.** For each stem below, the available pair is `output/diarized_transcripts/ai_role_classification/<stem>.json` and `output/kpi_validation_m5/results/<stem>_m5_validation.json`. Diagnostics compared stored model quotes with source text by equality and, for selected cases, literal containment. These are observations on saved samples, not accuracy estimates.

| Stem | Observation and future test |
|---|---|
| HDFC_Call4__3a0b23c3-a03d-48ef-babc-c8cac3a8f014 | Both wrong hints have one literal occurrence elsewhere; both overlap. Expect identified candidates, source seconds and pending review. The short “हाँ” occurs as an entire turn under both speakers (#14, #63, #68, #69); “और ऊपर से” occurs in #51 and #52 under different speakers. |
| KPI_testing2 (unqualified legacy filename) | Saved brokerage item at #20 is VERIFIED_PARTIAL. Its quote equals all of #19 (RM) and occurs inside #20 (CUSTOMER). Cited source text agrees with the role file. Expect two source candidates and disputed attribution. At #22 the unverified quote has no literal in-turn hit. This is a stronger ambiguity test than two identical full turns. |
| KPI_testing2__87d800bc-1b55-4724-bc94-d2e5fb08869a | Saved brokerage quotes have exact full-turn hits at their cited #20 and #22. Positive controls; separately check all excerpt competitors before accepting. |
| HDFC_Call4__6e64600f-9ab8-4a79-bdfc-6c691e9e196e | Same call label, different recording UUID; stored unauthorized-trading quote matches its own #11 exactly. Test isolation by UUID/digest. Do not borrow citations across runs. |
| KPI_testing8__32ff3af6-09e1-414a-b90f-230a7b15f059 | Legacy insurance evidence at #22 is UNVERIFIED; no literal in-turn substring match. Repeated “हम्म” spans different speakers. Useful negative control; absence of literal match does not establish absence of conduct. |

**Proposed tests.** Use a de-identified copy or synthetic text for committed tests. Label occurrence identity, attribution eligibility and policy sufficiency separately. Cover repeated spans in one turn, full-turn/substring competitors, optional vs invalid hints, NFC/whitespace offsets, punctuation in amounts, omitted negation, mixed scripts, multi-turn/multi-speaker evidence, bounds at duration, 59.999 display carry and missing raw claims. Before a production pilot compare shadow decisions with independent review of audio and source context. Report false automatic associations, abstentions, missed distinctive spans and review burden with denominators. Split by underlying recording family to avoid repeated call versions leaking across evaluation sets. No benchmark, reviewer adjudication or inference run was conducted here.

## 13–17. Phase 3 plan, exact file scope, risks and existing tests

**Proposed first implementation, subject to approval:** add only these three files for a shadow evaluator:

1. `app/kpi_validation/evidence_resolver.py` — versioned claim/candidate/result types and a pure occurrence resolver. Reject invalid source IDs, preserve original offsets, distinguish weak suggestions and record ambiguity.
2. `scripts/evaluate_m5_evidence_resolution.py` — explicitly selected saved M5/role pairs, recording/digest validation, support and counter-evidence replay, separate create-only output. No call to the validator, no model client and no writes under original audit directories. Reject mismatched inputs.
3. `tests/test_m5_evidence_resolver.py` — synthetic multilingual controls and isolated replay tests. Assert identical input bytes before/after; compare candidate sets and original claims, including the #19/#20 competing-speaker case.

**Approval gate.** Review shadow records for the incident, the cross-speaker ambiguity and exact controls. Require deterministic output, traceability and no conversion of fuzzy, ambiguous, overlapping/disputed or conflicting-hint candidates to automatic support. Agree on substantive policy review and raw-completion retention/access before separately authorizing any live integration.

**Keep untouched in Phase 3 shadow work.** All existing application files, particularly `app/kpi_validation/{kpi_rules,prompt_builder,llm_client,response_parser,quality_gate,schema,validator,transcript_loader,transcript_preprocessor,config}.py`, M4 diarization/classification, Phase 1 assessment/reporting, API, frontend and CLI, existing tests, source transcripts and historical result files. A future production integration would need separate review of the parser/schema/prompt boundary; it is outside this plan.

**Existing tests to retain.** `tests/test_kpi_validation_m5.py` includes TestH1EvidenceQuoteVerification, TestH1EvidenceMismatchTracking, TestH1QuoteVerificationHelpers, prompt/schema/legacy compatibility and Phase H2 gate tests. `tests/test_m5_trading_and_misconduct.py` covers policy behavior. `tests/test_reporting_assessment.py`, `tests/test_excel_reporter.py` and `frontend/tests/assessment.test.mjs` protect Phase 1 projections. No tests were run or changed for this read-only investigation.

**Limits.** Transcripts can reproduce ASR or diarization errors. Exact text does not prove acoustic speaker identity, prior consent, executor or margin authority. Legacy artifacts can lack raw claims. Conservative abstention may add review workload; expanding normalization may increase false accusations. Evaluate both before deployment.

## 18. Repository state and scope

Branch `call_audit_ui`, HEAD `774be12`, one commit ahead of its local tracking reference. At entry the tracked diff had seven modified files, 226 insertions and 359 deletions. These existing changes comprised Phase 1 changes in `app/api/audits.py`, `app/reporting/excel_reporter.py`, `frontend/src/App.css`, `frontend/src/App.jsx`, `scripts/generate_violation_report.py`, `tests/test_excel_reporter.py` and separate local edits in `app/kpi_validation/kpi_rules.py`. Existing untracked paths were `M5_EVIDENCE_MISMATCH_INVESTIGATION.md`, `app - Shortcut.lnk`, `input - Shortcut.lnk`, `app/reporting/assessment.py`, `frontend/tests/assessment.test.mjs` and `tests/test_reporting_assessment.py`. The proposal, Phase 1 implementation report and Excel workbooks in `output/reports/` are ignored by Git.

This report is in the explicitly requested repository-root `reports/` directory. It is the only new file from Phase 2. No code, tests, configuration, prompts, transcripts or historical audit results were modified. No Git state-changing commands or live inference were used.
