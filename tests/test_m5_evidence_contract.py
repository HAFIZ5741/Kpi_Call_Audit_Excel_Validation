from copy import deepcopy
from unittest.mock import Mock

import pytest

from app.kpi_validation.config import M5Config
from app.kpi_validation.decision_engine import ALLOWED_FACTS
from app.kpi_validation.evidence_contract import bind_row, semantic_issues
from app.kpi_validation.llm_client import LLMCompletionOutput, M5LLMError
from app.kpi_validation.schema import ProcessingMetadata
from app.kpi_validation.validator import FullConversationKPIValidator
from tests.test_m5_trading_and_misconduct import make_call


def extraction():
    return {"kpi_results": [{"kpi_name": "financial_misconduct", "topic": "PRESENT", "events": [{
        "description": "Return proposal", "material_conflict": False,
        "supporting_context": [{"segment_id": 0}], "counter_evidence": [], "unresolved_facts": [],
        "facts": [{"name": key, "value": "YES" if key == "rm_proposed" else "UNKNOWN",
                   "citations": [{"segment_id": 0}] if key == "rm_proposed" else []}
                  for key in sorted(ALLOWED_FACTS["financial_misconduct"] - {"allegation_refuted"})],
    }]}]}


def checks(assessment="SUPPORTED"):
    return {"event_checks": [{"event_index": 0, "description_supported": True,
                              "fact_checks": [{"name": "rm_proposed", "assessment": assessment,
                                               "reason": "The cited RM turn proposes a return."}]}]}


def test_binding_uses_only_source_text_and_role(tmp_path):
    transcript = make_call([("RM", "I can propose a return on your investment.")], tmp_path)
    raw = extraction()
    raw["kpi_results"][0]["events"][0]["supporting_context"][0].update(
        exact_quote="Pay me a personal fee.", speaker_role="CUSTOMER", evidence_explanation="Takes a fee")
    row = bind_row(raw, "financial_misconduct", transcript)
    ref = row["events"][0]["supporting_context"][0]
    assert ref["exact_quote"] == transcript.segments[0].text
    assert ref["speaker_role"] == "RM"
    assert "fee" not in ref["evidence_explanation"]
    assert raw["kpi_results"][0]["events"][0]["supporting_context"][0]["speaker_role"] == "CUSTOMER"


@pytest.mark.parametrize("failure", ["missing_fact", "bad_id", "unknown_role", "no_citation"])
def test_bad_contract_rejected(tmp_path, failure):
    transcript = make_call([("RM", "I propose an investment.")], tmp_path)
    raw = extraction()
    event = raw["kpi_results"][0]["events"][0]
    if failure == "missing_fact":
        event["facts"].pop()
    elif failure == "bad_id":
        event["supporting_context"][0]["segment_id"] = 999
    elif failure == "unknown_role":
        transcript.segments[0].speaker_role = "UNKNOWN"
    else:
        next(f for f in event["facts"] if f["name"] == "rm_proposed")["citations"] = []
    with pytest.raises(ValueError):
        bind_row(raw, "financial_misconduct", transcript)


@pytest.mark.parametrize("assessment", ["SUPPORTED", "UNSUPPORTED", "UNCLEAR"])
def test_semantic_check_rejects_real_quote_with_unsupported_meaning(tmp_path, assessment):
    transcript = make_call([("RM", "I propose a return, not a personal fee.")], tmp_path)
    row = bind_row(extraction(), "financial_misconduct", transcript)
    assert bool(semantic_issues(checks(assessment), row)) == (assessment != "SUPPORTED")
    assert semantic_issues({"event_checks": []}, row)


def test_strict_flow_repairs_schema_then_checks_meaning(tmp_path):
    transcript = make_call([("RM", "I propose a return on your investment.")], tmp_path)
    malformed = extraction()
    malformed["kpi_results"][0]["events"][0].pop("facts")
    client = Mock()
    client.complete.side_effect = [LLMCompletionOutput("", raw, ProcessingMetadata())
                                   for raw in (malformed, extraction(), checks())]
    metadata = []
    row = FullConversationKPIValidator(M5Config(prompt_version="5.1.0"), client)._strict_row(
        "financial_misconduct", transcript, "Full dialogue", metadata)
    assert len(metadata) == 3
    assert client.complete.call_count == 3
    assert "every required fact" not in row["events"][0]["description"]
    assert "facts must be an array" in client.complete.call_args_list[1].kwargs["system_prompt"]
    assert "INDEPENDENT MEANING CHECK" in client.complete.call_args.kwargs["system_prompt"]


def test_semantic_failure_cannot_become_confirmed_after_retry(tmp_path):
    transcript = make_call([("RM", "I propose a return.")], tmp_path)
    client = Mock()
    client.complete.side_effect = [LLMCompletionOutput("", deepcopy(raw), ProcessingMetadata())
                                   for raw in (extraction(), checks("UNSUPPORTED"), extraction(), checks("UNCLEAR"))]
    with pytest.raises(M5LLMError, match="meaning checks failed"):
        FullConversationKPIValidator(M5Config(prompt_version="5.1.0"), client)._strict_row(
            "financial_misconduct", transcript, "Full dialogue", [])
    assert client.complete.call_count == 4


def test_guided_generation_constrains_ids_and_required_fields(tmp_path):
    transcript = make_call([("RM", "Give me your OTP."), ("CUSTOMER", "No.")], tmp_path)
    transcript.segments[1].speaker_role = "UNKNOWN"
    key = "rm_requested_or_used_secret"
    facts = {k: {"value": "YES" if k == key else "UNKNOWN", "segments": [0] if k == key else []}
             for k in ALLOWED_FACTS["unauthorized_access"] - {"allegation_refuted"}}
    event = dict(description="OTP request", supporting_context=[0], counter_evidence=[], material_conflict=False,
                 unresolved_facts=[], facts=facts)
    check = dict(event_index=0, description_supported=True,
                 fact_checks=[dict(name=key, assessment="SUPPORTED", reason="RM requests the OTP.")])
    client = Mock()
    client.complete.side_effect = [LLMCompletionOutput("", raw, ProcessingMetadata())
                                   for raw in ({"events": [event]}, {"event_checks": [check]})]
    row = FullConversationKPIValidator(M5Config(prompt_version="5.2.0"), client)._strict_row("unauthorized_access", transcript, "dialogue", [])
    schema = client.complete.call_args_list[0].kwargs["output_schema"]["properties"]["events"]["items"]
    assert set(schema["properties"]["facts"]["required"]) == set(facts)
    assert schema["properties"]["supporting_context"]["items"]["enum"] == [0]
    assert row["events"][0]["supporting_context"][0]["exact_quote"] == "Give me your OTP."


@pytest.mark.parametrize("assessment,value", [("SUPPORTED", "YES"), ("UNCLEAR", "UNKNOWN")])
def test_compact_fact_review_uses_source_turn(tmp_path, assessment, value):
    transcript = make_call([("RM", "Give me your OTP.")], tmp_path)
    name = "unauthorized_access"
    key = "rm_requested_or_used_secret"
    fields = {k: [0] if k == key else [] for k in ALLOWED_FACTS[name] - {"allegation_refuted"}}
    event = dict(action="RM requests OTP", evidence=fields, contrary=[], uncertain=False)
    client = Mock()
    client.complete.side_effect = [LLMCompletionOutput("", data, ProcessingMetadata()) for data in
                                   ({"events": [event]}, {key: assessment})]
    row = FullConversationKPIValidator(M5Config(), client)._compact_row(name, transcript, "Dialogue", [], False)
    fact = next(f for f in row["events"][0]["facts"] if f["name"] == key)
    assert fact["value"] == value
    assert bool(row["events"][0]["unresolved_facts"]) == (assessment == "UNCLEAR")
