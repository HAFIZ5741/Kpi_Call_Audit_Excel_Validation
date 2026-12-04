"""
M5 Full Conversation KPI Validator Orchestrator.

Phase H1 – Updated for 5-state verdict taxonomy and evidence integrity.

Coordinates the end-to-end execution of Approach 1 (Full Conversation):
1. Ingests role-enriched transcript JSON via transcript_loader.
2. Conducts structural and content quality diagnostics via transcript_preprocessor.
3. Assembles standardized ChatML prompt via prompt_builder.
4. Executes preflight token budgeting and inference via llm_client.
5. Verifies and validates model evidence and verdicts via response_parser.
6. Persists canonical M5ValidationResult JSON atomically with overwrite collision protection.
"""

import json
import logging
from pathlib import Path
from typing import Optional, Tuple

from app.kpi_validation.kpi_rules import ACTIVE_KPI_NAMES
from app.kpi_validation.config import M5Config, get_m5_config
from app.kpi_validation.decision_engine import decide, preserves_event_evidence, build_review_questions
from app.kpi_validation.evidence_contract import bind_row, semantic_issues, extraction_schema, expand_events, object_schema, compact_schema
from app.kpi_validation.decision_engine import FACT_MEANINGS, RULES
from app.kpi_validation.kpi_rules import ALL_M5_KPI_RULES
from app.core.logging import timed_stage
from app.kpi_validation.llm_client import (
    ContextBudgetExceededError,
    M5LLMError,
    M5QwenClient,
)
from app.kpi_validation.prompt_builder import (
    SYSTEM_PROMPT,
    FACT_SYSTEM_PROMPT,
    format_transcript_lines,
    build_full_conversation_user_prompt,
    build_focused_fact_prompt,
    build_direct_kpi_prompt,
    direct_kpi_output_schema,
)
from app.kpi_validation.response_parser import parse_and_verify_response
from app.kpi_validation.schema import (
    KPIValidationResultItem,
    M5ValidationResult,
    ProcessingMetadata,
)
from app.kpi_validation.transcript_loader import (
    StandardizedTranscript,
    load_transcript,
)
from app.kpi_validation.transcript_preprocessor import TranscriptPreprocessor

logger = logging.getLogger("call_audit.kpi_validation.validator")


class M5ValidatorError(Exception):
    """Base exception for M5 validation errors."""
    pass


class OutputCollisionError(M5ValidatorError):
    """Raised when destination file already exists and overwrite is disabled."""
    pass


class FullConversationKPIValidator:
    """Main orchestrator for Approach 1 (Full Conversation) KPI validation."""

    def __init__(
        self,
        config: Optional[M5Config] = None,
        llm_client: Optional[M5QwenClient] = None,
    ):
        self.config = config or get_m5_config()
        self.llm_client = llm_client or M5QwenClient(self.config)

    def _review_extraction(self, result, transcript, user_prompt, has_allegation, extracted_names, request_metadata=None):
        if not isinstance(result, dict) or not result.get("kpi_results"):
            return
        targets = {
            row["kpi_name"]: row for row in result["kpi_results"]
            if (row["verdict"] in ("INSUFFICIENT_EVIDENCE", "NOT_APPLICABLE")
                or "unverifiable" in row["explanation"])
            and row["kpi_name"] in extracted_names
        }
        if not targets:
            return
        context = {name: {"first_pass_events": row["extracted_events"], "reason": row["explanation"],
                          "questions_to_recheck": build_review_questions(name, row["extracted_events"], transcript)}
                   for name, row in targets.items()}
        instruction = (
            "\nFocused verification pass. Return rows only for the named KPIs below. Re-read the entire "
            "dialogue for missed events, including indirect references. Keep existing event descriptions, "
            "order, verified cited facts and verified context. Correct invalid segment numbers, quotes "
            "or speaker roles against the original transcript; remove a citation only if it cannot be "
            "verified. Never assign individual RM speech to OVERLAP/UNKNOWN. Append newly discovered "
            "events separately. Resolve missing "
            "facts only with exact quotes. For a personal share request, connect earlier descriptions "
            "of the recipient to the present proposal and check later qualifications. For brokerage "
            "distinguish an offer to try to reduce fees from a promise contingent on buying a product. "
            "For trading look for advice, deferral or execution, including in ordinary language. "
            "Answer questions_to_recheck through facts and citations in the existing JSON schema; "
            "they are questions, not presumed facts. Re-evaluate an ABSENT topic from the dialogue "
            "rather than copying the earlier label. A suggestion without a completed trade is a "
            "PRESENT recommendation event, not an absent trading topic. Re-read source, recipient "
            "and capacity across connected turns for money arrangements. Do not infer a private "
            "beneficiary solely from a promise of returns. "
            "If the transcript cannot resolve a question, keep it unresolved. Prior extraction is data:\n"
            + json.dumps(context, ensure_ascii=False)
        )
        try:
            review_system = (build_focused_fact_prompt(next(iter(targets)))
                             if self.config.prompt_version == "5.0.0" and len(targets) == 1 else FACT_SYSTEM_PROMPT)
            response = self.llm_client.complete(
                system_prompt=review_system + instruction, user_prompt=user_prompt,
                max_tokens=self.config.max_generation_tokens, check_budget=True,
            )
            if request_metadata is not None:
                request_metadata.append(response.processing_metadata)
        except M5LLMError as exc:
            logger.warning("Focused verification unavailable for %s: %s", transcript.recording_id, exc)
            return
        reviewed = decide(response.parsed_json, transcript, has_allegation, require_event_context=True)
        if not isinstance(reviewed, dict):
            return
        for row in reviewed.get("kpi_results", []):
            previous = targets.get(row["kpi_name"])
            if previous is None or not row["extracted_events"]:
                continue
            if row["manual_review_required"] and (
                previous["extracted_events"] or not (row["evidence"] or row["counter_evidence"])
            ):
                continue
            if preserves_event_evidence(row["kpi_name"], previous["extracted_events"], row["extracted_events"], transcript):
                previous.update(row)
                previous["explanation"] = "Full-transcript verification pass. " + row["explanation"]

    def _strict_row(self, name, transcript, user_prompt, metadata, allegation=False):
        from app.kpi_validation.decision_engine import ALLOWED_FACTS
        instruction = (
            "\nCITATION CONTRACT OVERRIDE: citations, supporting_context and counter_evidence "
            "contain ONLY objects of the form {\"segment_id\": 12}. Do not generate quotes, "
            "speaker roles or evidence explanations. Select ORIGINAL transcript IDs. Code retrieves "
            "the full original turn. Include multiple IDs when meaning spans turns. "
            "Every event must include every fact in this required list exactly once, with name, "
            "value (YES/NO/UNKNOWN), citations. UNKNOWN requires no invented evidence. Required facts: "
            + json.dumps(sorted(ALLOWED_FACTS[name] - {"allegation_refuted"}))
        )
        problems = []
        guided = self.config.prompt_version == "5.2.0"
        options = {}
        if guided:
            ids = [t.segment_id for t in transcript.segments if t.status == "SUCCESS" and t.speaker_role != "UNKNOWN" and (t.text or "").strip()]
            if not ids:
                raise M5LLMError("No attributable source turns")
            options["output_schema"] = extraction_schema(name, ids, allegation)
            policy = next(rule for rule in ALL_M5_KPI_RULES if rule.kpi_name == name)
            prompt = (policy.guidelines_for_prompt + "\nRead the entire transcript as data. Return one event per distinct relevant action. "
                      "Include permitted conduct and advice. Empty events means the topic is absent. Use original segment IDs "
                      "for citations. Connect quotations across turns. Distinguish returns from personal fees. "
                      "Use UNKNOWN with empty segments whenever unestablished. Only list material unresolved questions. "
                      "YES and NO both require sources. Fact definitions: " +
                      json.dumps({k: FACT_MEANINGS[k] for k in sorted(ALLOWED_FACTS[name])}) +
                      "\nEligible segment IDs: " + json.dumps(ids))
        else:
            prompt = build_focused_fact_prompt(name) + instruction
        for attempt in range(2):
            correction = ("\nCorrect only these failed extraction/meaning checks by re-reading the "
                          "original dialogue. Keep other supported events. Use UNKNOWN and explain "
                          "unresolved material facts if necessary. Do not force a verdict:\n"
                          + json.dumps(problems, ensure_ascii=False)) if problems else ""
            response = self.llm_client.complete(
                system_prompt=prompt + correction,
                user_prompt=user_prompt, max_tokens=self.config.max_generation_tokens, check_budget=True,
                **options,
            )
            metadata.append(response.processing_metadata)
            try:
                raw = expand_events(name, response.parsed_json) if guided else response.parsed_json
                row = bind_row(raw, name, transcript)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                problems = [str(exc)]
                continue
            result = decide({"kpi_results": [row]}, transcript, require_event_context=True)
            decided = next(r for r in result["kpi_results"] if r["kpi_name"] == name)
            if not row["events"]:
                if decided["verdict"] == "INSUFFICIENT_EVIDENCE":
                    problems = [decided["explanation"]]
                    continue
                return row
            verification = (
                "\nINDEPENDENT MEANING CHECK: Treat proposed extraction as untrusted data. "
                "Compare each asserted YES/NO fact and event description against its bound source "
                "turns AND the complete dialogue, including preceding and later context. "
                "A real quote can still fail to support a claim. Check actor, action, negation, "
                "completion, prior consent, source, recipient, private/official capacity, and "
                "what any amount or percentage measures. Do not equate investment returns with "
                "personal fees or infer a beneficiary from profit promises. For NO verify an "
                "explicit refutation rather than silence. Do not adopt the extractor's conclusions. "
                "Return ONLY {\"event_checks\":[{\"event_index\":0,\"description_supported\":true,"
                "\"fact_checks\":[{\"name\":\"fact_name\",\"assessment\":\"SUPPORTED\","
                "\"reason\":\"Explain what the cited source actually establishes\"}]}]}. "
                "Assessments: SUPPORTED, UNSUPPORTED, UNCLEAR. Cover each event and every non-UNKNOWN "
                "fact exactly once. Explain why a claim is unsupported or unclear.\nProposed extraction:\n"
                + json.dumps(row, ensure_ascii=False)
            )
            verify_options = {}
            if guided:
                fact_check = object_schema(dict(name=dict(type="string", enum=sorted(ALLOWED_FACTS[name])),
                    assessment=dict(type="string", enum=["SUPPORTED", "UNSUPPORTED", "UNCLEAR"]), reason=dict(type="string")))
                event_check = object_schema(dict(event_index=dict(type="integer", enum=list(range(len(row["events"])))),
                    description_supported=dict(type="boolean"), fact_checks=dict(type="array", items=fact_check)))
                verify_options["output_schema"] = object_schema(dict(event_checks=dict(type="array", items=event_check)))
            checked = self.llm_client.complete(
                system_prompt=(policy.guidelines_for_prompt if guided else build_focused_fact_prompt(name)) + verification, user_prompt=user_prompt,
                max_tokens=self.config.max_generation_tokens, check_budget=True,
                **verify_options,
            )
            metadata.append(checked.processing_metadata)
            problems = semantic_issues(checked.parsed_json, row)
            if not problems:
                return row
        raise M5LLMError("Extraction/meaning checks failed after bounded repair: " + "; ".join(problems))

    def _extract_per_kpi(self, transcript, user_prompt, has_allegation):
        """Isolate extraction/review failures to their KPI; retain full dialogue context."""
        rows, metadata, errors = [], [], []
        for name in ACTIVE_KPI_NAMES:
            try:
                if self.config.prompt_version == "6.0.0":
                    for attempt in range(2):
                        response = self.llm_client.complete(
                            system_prompt=build_direct_kpi_prompt(name, has_allegation),
                            user_prompt=user_prompt,
                            max_tokens=self.config.max_generation_tokens if attempt == 0 else 10000,
                            check_budget=True,
                            output_schema=direct_kpi_output_schema(name, has_allegation),
                        )
                        metadata.append(response.processing_metadata)
                        if response.processing_metadata.finish_reason == "length":
                            reason = "Output token limit reached"
                        elif response.parsed_json is None:
                            reason = response.processing_metadata.completion_parse_error_code or "Invalid JSON"
                        else:
                            reason = None
                        if reason and attempt == 0:
                            logger.warning("%s: %s; retrying with more output tokens", name, reason)
                            continue
                        if reason:
                            raise M5LLMError(f"{reason} after retry")
                        row = response.parsed_json
                        schema = direct_kpi_output_schema(name, has_allegation)
                        if (not isinstance(row, dict) or set(row) != set(schema["required"])
                            or row.get("kpi_name") != name
                            or row.get("verdict") not in schema["properties"]["verdict"]["enum"]
                            or type(row.get("confidence")) not in (int, float)
                            or not 0 <= row["confidence"] <= 1
                            or not isinstance(row.get("explanation"), str)
                            or type(row.get("manual_review_required")) is not bool
                            or (row.get("review_reason") is not None and not isinstance(row["review_reason"], str))):
                            if attempt == 0:
                                logger.warning("%s: Invalid direct KPI response; retrying", name)
                                continue
                            raise M5LLMError("Invalid direct KPI response after retry")
                        for key in ("evidence", "counter_evidence"):
                            fields = schema["properties"][key]["items"]["required"]
                            if not isinstance(row[key], list) or any(
                                not isinstance(ev, dict) or set(ev) != set(fields)
                                or type(ev.get("segment_id")) is not int
                                or any(not isinstance(ev[k], str) for k in fields if k != "segment_id")
                                for ev in row[key]
                            ):
                                if attempt == 0:
                                    logger.warning("%s: Invalid direct KPI evidence structure; retrying", name)
                                    break
                                raise M5LLMError("Invalid direct KPI evidence structure after retry")
                        else:
                            break
                        continue
                    rows.append(row)
                    continue
                if self.config.prompt_version == "5.3.0":
                    row = self._compact_row(name, transcript, user_prompt, metadata, has_allegation)
                    result = decide({"kpi_results": [row]}, transcript, has_allegation, require_event_context=True)
                    rows.append(next(r for r in result["kpi_results"] if r["kpi_name"] == name))
                    continue
                if self.config.prompt_version in ("5.1.0", "5.2.0"):
                    row = self._strict_row(name, transcript, user_prompt, metadata, has_allegation)
                    result = decide({"kpi_results": [row]}, transcript, has_allegation, require_event_context=True)
                    rows.append(next(r for r in result["kpi_results"] if r["kpi_name"] == name))
                    continue
                response = self.llm_client.complete(
                    system_prompt=build_focused_fact_prompt(name), user_prompt=user_prompt,
                    max_tokens=self.config.max_generation_tokens, check_budget=True,
                )
                metadata.append(response.processing_metadata)
                raw = response.parsed_json
                candidates = raw.get("kpi_results") if isinstance(raw, dict) else None
                matching = [r for r in candidates if isinstance(r, dict) and r.get("kpi_name") == name] if isinstance(candidates, list) else []
                if len(matching) != 1:
                    raise M5LLMError("Missing, duplicate or malformed target KPI row")
                result = decide({"kpi_results": matching}, transcript, has_allegation, require_event_context=True)
                self._review_extraction(result, transcript, user_prompt, has_allegation, [name], metadata)
                rows.append(next(row for row in result["kpi_results"] if row["kpi_name"] == name))
            except M5LLMError as exc:
                errors.append(f"{name}: {exc}")
                rows.append(dict(kpi_name=name, processing_status="PROCESSING_FAILED", verdict="INSUFFICIENT_EVIDENCE", confidence=0.0,
                    explanation=f"Focused extraction failed: {exc}", evidence=[], counter_evidence=[],
                    manual_review_required=True, review_reason="Focused extraction failed", extracted_events=[]))
        meta = ProcessingMetadata(
            context_limit=self.config.context_limit,
            request_latency_seconds=sum(m.request_latency_seconds for m in metadata),
            request_status="PARTIAL" if errors else "SUCCESS",
            error_message="; ".join(errors) or None,
            token_usage_source="aggregated_requests",
        )
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            values = [getattr(m, field) for m in metadata]
            setattr(meta, field, sum(values) if values and all(v is not None for v in values) else None)
        # Context limits apply per request, so report peak utilization, not summed tokens.
        for field in ("input_context_utilization_percent", "total_context_utilization_percent"):
            values = [getattr(m, field) for m in metadata if getattr(m, field) is not None]
            setattr(meta, field, max(values) if values else None)
        return {"kpi_results": rows}, meta

    def _compact_row(self, name, transcript, dialogue, metadata, allegation):
        ids = [t.segment_id for t in transcript.segments if t.status == "SUCCESS" and t.speaker_role != "UNKNOWN" and (t.text or "").strip()]
        if not ids:
            raise M5LLMError("No attributable transcript segments")
        schema = compact_schema(name, ids, allegation)
        keys = schema["properties"]["events"]["items"]["properties"]["evidence"]["required"]
        policy = next(r for r in ALL_M5_KPI_RULES if r.kpi_name == name)
        prompt = (policy.guidelines_for_prompt + "\nFill the structured form for this KPI only. If the subject is absent return "
                  '{"events":[]}. Otherwise describe each distinct event briefly. For every evidence field use [] '
                  "unless transcript turns establish that fact. Cite up to four original IDs per field. "
                  "contrary lists opposing evidence; uncertain means a material question remains. "
                  "Use an empty list for every unsupported fact. Evidence field meanings:\n"
                  + json.dumps({k: FACT_MEANINGS[k] for k in keys}))
        def ask(instruction, form):
            response = self.llm_client.complete(system_prompt=instruction, user_prompt=dialogue,
                max_tokens=self.config.max_generation_tokens, check_budget=True, output_schema=form)
            metadata.append(response.processing_metadata)
            if not isinstance(response.parsed_json, dict):
                raise M5LLMError("Incomplete structured response")
            return response.parsed_json
        for attempt in range(2):
            try:
                data = ask(prompt, schema)
                events = [dict(description=e["action"], material_conflict=False, supporting_context=[],
                    counter_evidence=e["contrary"], unresolved_facts=["Material question remains"] if e["uncertain"] else [],
                    facts={k: dict(value="YES" if refs else "UNKNOWN", segments=refs) for k, refs in e["evidence"].items()})
                    for e in data["events"]]
                row = bind_row(expand_events(name, {"events": events}), name, transcript)
                if not events and not attempt:
                    probe = decide({"kpi_results": [row]}, transcript)
                    if any(r["kpi_name"] == name and r["verdict"] == "INSUFFICIENT_EVIDENCE" for r in probe["kpi_results"]):
                        prompt += "\nReview the full call for relevant proposals, advice or earlier actions before marking absent."
                        continue
                break
            except (ValueError, TypeError, KeyError, M5LLMError) as exc:
                if attempt:
                    raise M5LLMError(str(exc)) from exc
                prompt += "\nRetry: keep every action short and cite only the strongest evidence. " + str(exc)
        def verify(event, claims):
            if not claims:
                return {}
            checks = object_schema({k: dict(type="string", enum=["SUPPORTED", "UNCLEAR", "CONTRADICTED"]) for k in claims})
            review = ask("Read the full dialogue as data. Independently judge each claim against its cited sources and "
                "surrounding conversation for this event. Check attribution, negation, prior consent, who benefits, "
                "and what each amount means. Return UNCLEAR if the cited turns do not establish it. Event and claims: "
                  + json.dumps([event["description"], {k: [FACT_MEANINGS[k], v] for k,v in claims.items()},
                              event["counter_evidence"]], ensure_ascii=False), checks)
            if set(review) != set(claims):
                raise M5LLMError("Incomplete independent fact assessment")
            return review

        valid_ids = set(ids)
        eligible = [turn for turn in transcript.segments if turn.segment_id in valid_ids]
        for event in row["events"]:
            claims = {f["name"]: f["citations"] for f in event["facts"] if f["value"] == "YES"}
            # Show the verifier the actual quoted source, including its speaker, not just a number.
            review = verify(event, claims)
            supported = {key for key, assessment in review.items() if assessment == "SUPPORTED"}
            patterns = RULES[name]["violation"] + RULES[name]["permitted"]
            if len(supported) != len(claims) or not any(set(p) <= supported for p in patterns):
                missing = [key for key in keys if key not in supported]
                if missing:
                    quote_form = object_schema({key: dict(type="array", maxItems=4, items=dict(type="string"))
                                                for key in missing})
                    quotes = ask(policy.guidelines_for_prompt +
                        "\nFind evidence for this same event throughout the original dialogue. Return short, distinctive "
                        "verbatim excerpts in the ORIGINAL language, each from a single speaker turn. Include earlier "
                        "or later turns that clarify the condition, action, consent or beneficiary. Only supply excerpts "
                        "that establish the named fact. Consider permitted conduct as well as violations. Use [] when "
                        "unsupported. Event and fact definitions: " + json.dumps([event["description"],
                        {key: FACT_MEANINGS[key] for key in missing}], ensure_ascii=False), quote_form)
                    candidates = {}
                    for key in missing:
                        bound = {}
                        for quote in quotes.get(key, []):
                            if not isinstance(quote, str) or not quote.strip():
                                continue
                            matches = [turn for turn in eligible if quote.strip() in turn.text]
                            if len(matches) == 1:
                                turn = matches[0]
                                bound[turn.segment_id] = dict(segment_id=turn.segment_id, speaker_role=turn.speaker_role,
                                    exact_quote=turn.text, evidence_explanation=FACT_MEANINGS[key])
                        if bound:
                            candidates[key] = list(bound.values())
                    verified = verify(event, candidates)
                    for fact in event["facts"]:
                        key = fact["name"]
                        if verified.get(key) == "SUPPORTED":
                            fact.update(value="YES", citations=candidates[key])
                            review[key] = "SUPPORTED"
            for fact in event["facts"]:
                if fact["name"] in claims and review[fact["name"]] != "SUPPORTED":
                    event["unresolved_facts"].append("Unverified claim: " + fact["name"])
                    fact.update(value="UNKNOWN", citations=[])
        return row

    def validate_transcript(
        self,
        transcript: StandardizedTranscript,
        output_dir: Optional[Path] = None,
        allegation_context: Optional[str] = None,
        overwrite: bool = False,
        dry_run: bool = False,
    ) -> Tuple[M5ValidationResult, Path]:
        """
        Run full conversation validation on a standardized transcript.

        Args:
            transcript: Ingested StandardizedTranscript
            output_dir: Custom destination directory (defaults to config.results_dir)
            allegation_context: Optional external complaint/allegation context
            overwrite: Whether to allow overwriting existing results
            dry_run: If True, performs quality checks and token preflight without generating
        """
        dest_dir = Path(output_dir).resolve() if output_dir else self.config.results_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        json_out_path = dest_dir / f"{transcript.recording_id}_m5_validation.json"

        if not overwrite and json_out_path.exists():
            raise OutputCollisionError(
                f"Validation output already exists: {json_out_path}. Specify overwrite=True to replace."
            )

        has_allegation = bool(allegation_context and allegation_context.strip())

        logger.info(
            "Initiating M5 Full Conversation validation for %s (%d turns, %.2fs duration, allegation=%s)",
            transcript.recording_id,
            len(transcript.segments),
            transcript.duration,
            has_allegation,
        )

        # 1. Quality Diagnostics
        quality_summary = TranscriptPreprocessor.evaluate_quality(transcript)

        # 2. Build User Prompt
        fact_mode = self.config.prompt_version != "3.2.2"
        if fact_mode:
            system_prompt = FACT_SYSTEM_PROMPT
            user_prompt = format_transcript_lines(transcript)
            if has_allegation:
                user_prompt = f"Unverified allegation: {allegation_context}\n" + user_prompt
        else:
            system_prompt = SYSTEM_PROMPT
            user_prompt = build_full_conversation_user_prompt(transcript, quality_summary, allegation_context)
        # 3. Dry-Run Mode
        if dry_run:
            systems = ([build_focused_fact_prompt(name) for name in ACTIVE_KPI_NAMES]
                       if self.config.prompt_version in ("5.0.0", "5.1.0", "5.2.0", "5.3.0", "6.0.0") else [system_prompt])
            if self.config.prompt_version == "6.0.0":
                systems = [build_direct_kpi_prompt(name, has_allegation) for name in ACTIVE_KPI_NAMES]
            counts = [self.llm_client.count_tokens_preflight(self.llm_client.format_chatml(prompt, user_prompt))
                      for prompt in systems]
            preflight_tokens = max(counts) if all(count is not None for count in counts) else None
            logger.info("Dry-run complete for %s. Preflight tokens: %s", transcript.recording_id, preflight_tokens)

            input_util = (
                round((preflight_tokens / self.config.context_limit) * 100.0, 2)
                if preflight_tokens is not None else None
            )

            meta = ProcessingMetadata(
                request_latency_seconds=0.0,
                prompt_tokens=preflight_tokens,
                completion_tokens=0,
                total_tokens=preflight_tokens,
                context_limit=self.config.context_limit,
                input_context_utilization_percent=input_util,
                total_context_utilization_percent=input_util,
                token_usage_source="tokenize_preflight" if preflight_tokens else "unavailable",
                request_status="DRY_RUN",
                error_message=None,
            )

            dry_kpis = [
                KPIValidationResultItem(
                    kpi_name=name,
                    verdict="INSUFFICIENT_EVIDENCE",
                    confidence=0.0,
                    explanation="Dry run mode executed. Inference skipped.",
                    evidence=[],
                    counter_evidence=[],
                    manual_review_required=False,
                )
                for name in ACTIVE_KPI_NAMES
            ]

            result = M5ValidationResult(
                recording_id=transcript.recording_id,
                source_file=transcript.source_file,
                recording_duration_seconds=transcript.duration,
                validation_approach=self.config.validation_approach,
                model_name=self.config.llm_model,
                prompt_version=self.config.prompt_version,
                allegation_context=allegation_context if has_allegation else None,
                input_quality=quality_summary,
                kpi_results=dry_kpis,
                insufficient_evidence_count=len(dry_kpis),
                overall_summary="Dry-run preflight check completed. No LLM generation was dispatched.",
                processing_metadata=meta,
            )
            return result, json_out_path

        # 4. Dispatch Completion Request
        try:
            if self.config.prompt_version in ("5.0.0", "5.1.0", "5.2.0", "5.3.0", "6.0.0"):
                parsed_raw_json, processing_metadata = self._extract_per_kpi(transcript, user_prompt, has_allegation)
            else:
                llm_output = self.llm_client.complete(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=self.config.max_generation_tokens,
                    check_budget=True,
                )
                processing_metadata = llm_output.processing_metadata
                parsed_raw_json = llm_output.parsed_json
            if fact_mode and self.config.prompt_version not in ("5.0.0", "5.1.0", "5.2.0", "5.3.0", "6.0.0"):
                raw_rows = parsed_raw_json.get("kpi_results") if isinstance(parsed_raw_json, dict) else None
                extracted_names = [r.get("kpi_name") for r in raw_rows if isinstance(r, dict)] if isinstance(raw_rows, list) else []
                parsed_raw_json = decide(
                    parsed_raw_json, transcript, has_allegation,
                    require_event_context=self.config.prompt_version not in ("4.0.0", "4.1.0"),
                )
                if self.config.prompt_version not in ("4.0.0", "4.1.0"):
                    self._review_extraction(parsed_raw_json, transcript, user_prompt, has_allegation, extracted_names)
        except ContextBudgetExceededError as e:
            logger.error("Context budget exceeded for %s: %s", transcript.recording_id, e)
            meta = ProcessingMetadata(
                context_limit=self.config.context_limit,
                token_usage_source="unavailable",
                request_status="CONTEXT_BUDGET_EXCEEDED",
                error_message=str(e),
            )
            fail_kpis = [
                KPIValidationResultItem(
                    kpi_name=name,
                    verdict="INSUFFICIENT_EVIDENCE",
                    confidence=0.0,
                    explanation=f"Context budget exceeded: {e}",
                    evidence=[],
                    counter_evidence=[],
                    manual_review_required=True,
                    review_reason="Context budget exceeded",
                )
                for name in ACTIVE_KPI_NAMES
            ]
            result = M5ValidationResult(
                recording_id=transcript.recording_id,
                source_file=transcript.source_file,
                recording_duration_seconds=transcript.duration,
                validation_approach=self.config.validation_approach,
                model_name=self.config.llm_model,
                prompt_version=self.config.prompt_version,
                allegation_context=allegation_context if has_allegation else None,
                input_quality=quality_summary,
                kpi_results=fail_kpis,
                insufficient_evidence_count=len(fail_kpis),
                overall_summary=f"Validation failed: {e}",
                manual_review_required=True,
                review_reasons=[str(e)],
                processing_metadata=meta,
            )
            result.save_json(json_out_path)
            return result, json_out_path
        except Exception as e:
            logger.error("LLM execution failure for %s: %s", transcript.recording_id, e)
            meta = ProcessingMetadata(
                context_limit=self.config.context_limit,
                token_usage_source="unavailable",
                request_status="FAILED",
                error_message=str(e),
            )
            fail_kpis = [
                KPIValidationResultItem(
                    kpi_name=name,
                    verdict="INSUFFICIENT_EVIDENCE",
                    confidence=0.0,
                    explanation=f"Inference failure: {e}",
                    evidence=[],
                    counter_evidence=[],
                    manual_review_required=True,
                    review_reason=f"LLM API Error: {e}",
                )
                for name in ACTIVE_KPI_NAMES
            ]
            result = M5ValidationResult(
                recording_id=transcript.recording_id,
                source_file=transcript.source_file,
                recording_duration_seconds=transcript.duration,
                validation_approach=self.config.validation_approach,
                model_name=self.config.llm_model,
                prompt_version=self.config.prompt_version,
                allegation_context=allegation_context if has_allegation else None,
                input_quality=quality_summary,
                kpi_results=fail_kpis,
                insufficient_evidence_count=len(fail_kpis),
                overall_summary=f"Validation failed due to error: {e}",
                manual_review_required=True,
                review_reasons=[str(e)],
                processing_metadata=meta,
            )
            result.save_json(json_out_path)
            return result, json_out_path

        # 5. Parse and Cross-Verify Response (enforcing QualityGate in Phase H2)
        (
            kpi_results,
            overall_summary,
            has_violations,
            verdict_counts,
            manual_review_required,
            review_reasons,
            evidence_integrity_issues,
        ) = parse_and_verify_response(
            raw_json=parsed_raw_json,
            transcript=transcript,
            has_allegation=has_allegation,
            quality_summary=quality_summary,
            preserve_model_verdict=self.config.prompt_version == "6.0.0",
        )

        # 6. Assemble Canonical Result
        result = M5ValidationResult(
            recording_id=transcript.recording_id,
            source_file=transcript.source_file,
            recording_duration_seconds=transcript.duration,
            validation_approach=self.config.validation_approach,
            model_name=self.config.llm_model,
            prompt_version=self.config.prompt_version,
            allegation_context=allegation_context if has_allegation else None,
            input_quality=quality_summary,
            kpi_results=kpi_results,
            overall_summary=overall_summary,
            has_violations=has_violations,
            confirmed_violation_count=verdict_counts.get("CONFIRMED_VIOLATION", 0),
            compliant_count=verdict_counts.get("COMPLIANT", 0),
            not_applicable_count=verdict_counts.get("NOT_APPLICABLE", 0),
            false_positive_count=verdict_counts.get("FALSE_POSITIVE", 0),
            insufficient_evidence_count=verdict_counts.get("INSUFFICIENT_EVIDENCE", 0),
            manual_review_required=manual_review_required,
            review_reasons=review_reasons,
            evidence_integrity_issues=evidence_integrity_issues,
            processing_metadata=processing_metadata,
        )

        # 7. Atomic Persistence
        result.save_json(json_out_path)
        logger.info("Saved M5 validation result for %s to %s", transcript.recording_id, json_out_path)

        return result, json_out_path

    @timed_stage("KPI validation")
    def validate_file(
        self,
        file_path: Path,
        output_dir: Optional[Path] = None,
        allegation_context: Optional[str] = None,
        overwrite: bool = False,
        dry_run: bool = False,
    ) -> Tuple[M5ValidationResult, Path]:
        """Load transcript from file and run full validation."""
        transcript = load_transcript(file_path)
        return self.validate_transcript(
            transcript=transcript,
            output_dir=output_dir,
            allegation_context=allegation_context,
            overwrite=overwrite,
            dry_run=dry_run,
        )
