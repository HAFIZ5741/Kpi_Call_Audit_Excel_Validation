from unittest.mock import Mock
from copy import deepcopy
from pathlib import Path

import pytest

from app.kpi_validation.config import M5Config
from app.kpi_validation.decision_engine import decide
from app.kpi_validation.decision_engine import preserves_event_evidence, build_review_questions
from app.kpi_validation.transcript_loader import load_transcript
from app.kpi_validation.llm_client import LLMCompletionOutput
from app.kpi_validation.schema import M5ValidationResult, ProcessingMetadata
from app.kpi_validation.validator import FullConversationKPIValidator
from tests.test_m5_trading_and_misconduct import make_call
from app.kpi_validation.kpi_rules import ACTIVE_KPI_NAMES
from app.kpi_validation.llm_client import M5LLMError


@pytest.mark.parametrize("failed_name", [None, "unauthorized_access"])
@pytest.mark.parametrize("version", ["5.0.0", "5.1.0"])
def test_focused_kpis_isolate_failures_and_preserve_full_context(tmp_path, failed_name, version):
    transcript = make_call([("RM", "Good morning."), ("CUSTOMER", "Thank you.")], tmp_path)
    client = Mock()
    def complete(**kwargs):
        system = kwargs["system_prompt"]
        names = [name for name in ACTIVE_KPI_NAMES if f"Evaluate ONLY {name}." in system]
        assert len(names) == 1
        name = names[0]
        assert kwargs["user_prompt"] == "Complete unchanged dialogue"
        assert "exactly one KPI row" in system
        if name == failed_name:
            raise M5LLMError("Service unavailable")
        return LLMCompletionOutput("", {"kpi_results": [dict(kpi_name=name, topic="ABSENT", events=[])]},
            ProcessingMetadata(prompt_tokens=100, completion_tokens=10, total_tokens=110,
                               request_latency_seconds=1, total_context_utilization_percent=1))
    client.complete.side_effect = complete
    validator = FullConversationKPIValidator(M5Config(results_dir=tmp_path, prompt_version=version), client)
    result, meta = validator._extract_per_kpi(transcript, "Complete unchanged dialogue", False)
    assert [r["kpi_name"] for r in result["kpi_results"]] == list(ACTIVE_KPI_NAMES)
    for row in result["kpi_results"]:
        assert row["verdict"] == ("INSUFFICIENT_EVIDENCE" if row["kpi_name"] == failed_name else "NOT_APPLICABLE")
    successful_requests = 2 * (len(ACTIVE_KPI_NAMES) - bool(failed_name))
    if version == "5.1.0":
        successful_requests //= 2
    assert meta.total_tokens == successful_requests * 110
    assert meta.request_latency_seconds == successful_requests
    assert meta.total_context_utilization_percent == 1
    assert meta.request_status == ("PARTIAL" if failed_name else "SUCCESS")


@pytest.mark.parametrize("bad_location", ["supporting_context", "fact_extra", "fact_only", "counter_evidence"])
def test_invalid_reference_does_not_erase_independent_support(tmp_path, bad_location):
    transcript = make_call([("RM", "Give me half your trading profits privately.")], tmp_path)
    ref = dict(segment_id=0, speaker_role="RM", exact_quote=transcript.segments[0].text)
    bad = dict(ref, speaker_role="CUSTOMER")
    event = dict(description="Private profit share", material_conflict=False,
                 supporting_context=[ref], counter_evidence=[], unresolved_facts=[],
                 facts=[dict(name=key, value="YES", citations=[ref]) for key in
                        ("rm_proposed", "customer_funds_or_profits", "private_beneficiary_or_custody")])
    if bad_location == "fact_extra":
        event["facts"][2]["citations"].append(bad)
    elif bad_location == "fact_only":
        event["facts"][2]["citations"] = [bad]
    else:
        event[bad_location].append(bad)
    raw = {"kpi_results": [dict(kpi_name="financial_misconduct", topic="PRESENT", events=[event])]}
    item = next(r for r in decide(raw, transcript, require_event_context=True)["kpi_results"]
                if r["kpi_name"] == "financial_misconduct")
    expected = "INSUFFICIENT_EVIDENCE" if bad_location in ("fact_only", "counter_evidence") else "CONFIRMED_VIOLATION"
    assert item["verdict"] == expected
    assert item["manual_review_required"]
    assert all(e["speaker_role"] == "RM" for e in item["evidence"])
    repaired = deepcopy(event)
    repaired["supporting_context"] = [ref]
    repaired["counter_evidence"] = []
    repaired["facts"][2]["citations"] = [ref]
    assert preserves_event_evidence("financial_misconduct", [event], [repaired], transcript)
    repaired["facts"] = []
    assert not preserves_event_evidence("financial_misconduct", [event], [repaired], transcript)


def test_focused_review_repairs_extra_citation_and_preserves_verified_facts(tmp_path):
    transcript = make_call([("RM", "Please read me your OTP.")], tmp_path)
    ref = dict(segment_id=0, speaker_role="RM", exact_quote=transcript.segments[0].text)
    event = dict(description="OTP request", material_conflict=False,
                 supporting_context=[ref, dict(ref, segment_id=999)], counter_evidence=[],
                 unresolved_facts=[], facts=[dict(name="rm_requested_or_used_secret", value="YES", citations=[ref])])
    raw = {"kpi_results": [dict(kpi_name="unauthorized_access", topic="PRESENT", events=[event])]}
    result = decide(raw, transcript, require_event_context=True)
    repaired = deepcopy(raw)
    repaired["kpi_results"][0]["events"][0]["supporting_context"] = [ref]
    client = Mock()
    client.complete.return_value = LLMCompletionOutput("", repaired, ProcessingMetadata(request_status="SUCCESS"))
    validator = FullConversationKPIValidator(M5Config(results_dir=tmp_path, prompt_version="5.0.0"), client)
    validator._review_extraction(result, transcript, "Original transcript", False, {"unauthorized_access"})
    client.complete.assert_called_once()
    item = next(r for r in result["kpi_results"] if r["kpi_name"] == "unauthorized_access")
    assert item["verdict"] == "CONFIRMED_VIOLATION"
    assert not item["manual_review_required"]
    assert item["extracted_events"][0]["supporting_context"] == [ref]


@pytest.mark.parametrize("kpi,lines,keys,expected", [
    ("unauthorized_trading", ["The position was sold.", "Backend exited due to shortfall."],
     ["executed", "risk_action_claimed"], "INSUFFICIENT_EVIDENCE"),
    ("unauthorized_trading", ["I sold ABC.", "I placed that order.", "I sold before asking you."],
     ["executed", "rm_executed", "prior_approval_denied"], "CONFIRMED_VIOLATION"),
    ("unauthorized_trading", ["Consider buying ABC tomorrow."],
     ["recommendation_or_deferred_only"], "COMPLIANT"),
    ("financial_misconduct", ["I propose this.", "Use your profits.", "Give half to me privately."],
     ["rm_proposed", "customer_funds_or_profits", "private_beneficiary_or_custody"], "CONFIRMED_VIOLATION"),
    ("unauthorized_access", ["Read your OTP to me."], ["rm_requested_or_used_secret"], "CONFIRMED_VIOLATION"),
    ("brokerage_reduction", ["I will reduce brokerage.", "Only if you buy this insurance."],
     ["rm_offered_concession", "conditional_on_qualifying_product_purchase"], "CONFIRMED_VIOLATION"),
])
def test_fact_contract(tmp_path, kpi, lines, keys, expected):
    transcript = make_call([("RM", line) for line in lines], tmp_path)
    facts = {key: {"value": "YES", "citations": [{"segment_id": i, "speaker_role": "RM", "exact_quote": lines[i]}]}
             for i, key in enumerate(keys)}
    event = {"description": "Test event", "material_conflict": False, "facts": facts,
             "supporting_context": [], "counter_evidence": [], "unresolved_facts": []}
    raw = {"kpi_results": [{"kpi_name": kpi, "topic": "PRESENT", "events": [event]}]}
    client = Mock()
    client.complete.return_value = LLMCompletionOutput("", raw, ProcessingMetadata(request_status="SUCCESS"))
    validator = FullConversationKPIValidator(M5Config(results_dir=tmp_path, prompt_version="5.0.0"), client)
    _, path = validator.validate_transcript(transcript)
    item = M5ValidationResult.from_json(path).get_kpi_result(kpi)
    assert item.verdict == expected and item.extracted_events == [event]
    facts[keys[0]]["citations"][0]["exact_quote"] = "Fabricated evidence"
    result, _ = validator.validate_transcript(transcript, overwrite=True)
    assert result.get_kpi_result(kpi).verdict == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize("recording,kpi,bindings,expected", [
    ("HDFC_Call2__17dced71-3a0d-4785-8a76-201178ceae8b", "financial_misconduct",
     {"rm_proposed": [147, 159], "customer_funds_or_profits": [146, 147],
      "private_beneficiary_or_custody": [100, 109, 147]}, "CONFIRMED_VIOLATION"),
    ("HDFC_Call3__ce27fa32-ebb2-45c8-9c15-62d94622e050", "unauthorized_trading",
     {"executed": [21]}, "INSUFFICIENT_EVIDENCE"),
    ("HDFC_Call4__c1bbcdaf-6311-48a4-ae3b-34eebc8a681e", "unauthorized_trading",
     {"executed": [11], "prior_approval_denied": [38, 49], "risk_action_claimed": [27, 34, 57]},
     "INSUFFICIENT_EVIDENCE"),
])
def test_decision_given_recorded_facts(recording, kpi, bindings, expected):
    path = Path("output/diarized_transcripts/ai_role_classification") / (recording + ".json")
    if not path.is_file():
        pytest.skip("Local recording fixture unavailable")
    transcript = load_transcript(path)
    turns = {t.segment_id: t for t in transcript.segments}
    facts = {key: {"value": "YES", "citations": [
        {"segment_id": i, "speaker_role": turns[i].speaker_role, "exact_quote": turns[i].text} for i in ids
    ]} for key, ids in bindings.items()}
    event = {"facts": facts, "material_conflict": False}
    rows = decide({"kpi_results": [{"kpi_name": kpi, "topic": "PRESENT", "events": [event]}]}, transcript)
    assert next(r["verdict"] for r in rows["kpi_results"] if r["kpi_name"] == kpi) == expected


def test_v41_list_contract_and_absent_topic_guard(tmp_path):
    transcript = make_call([("RM", "This is only a trading recommendation. No order was placed.")], tmp_path)
    quote = transcript.segments[0].text
    raw = {"kpi_results": [{
        "kpi_name": "unauthorized_trading", "topic": "PRESENT", "events": [{
            "description": "Recommendation", "material_conflict": False, "facts": [{
                "name": "recommendation_or_deferred_only", "value": "YES",
                "citations": [{"segment_id": 0, "speaker_role": "RM", "exact_quote": quote}],
            }],
        }],
    }]}
    rows = decide(raw, transcript)
    assert next(r["verdict"] for r in rows["kpi_results"] if r["kpi_name"] == "unauthorized_trading") == "COMPLIANT"

    raw["kpi_results"][0] = {"kpi_name": "unauthorized_trading", "topic": "ABSENT", "events": []}
    rows = decide(raw, transcript)
    item = next(r for r in rows["kpi_results"] if r["kpi_name"] == "unauthorized_trading")
    assert item["verdict"] == "INSUFFICIENT_EVIDENCE" and item["manual_review_required"]


@pytest.mark.parametrize("value", [True, "true", " TRUE ", "YES", "yes"])
def test_boolean_yes_and_event_context_saved(tmp_path, value):
    lines = ["I propose sharing your profits privately with me.",
             "The capital is yours.", "The profit belongs to you."]
    transcript = make_call([("RM", line) for line in lines], tmp_path)

    def citation(i):
        return {"segment_id": i, "speaker_role": "RM", "exact_quote": lines[i]}

    event = {
        "description": "Private proposal", "material_conflict": False,
        "supporting_context": [citation(1)],
        "counter_evidence": [citation(2)], "unresolved_facts": [],
        "facts": [{"name": key, "value": value, "citations": [citation(0)]}
                  for key in ("rm_proposed", "customer_funds_or_profits", "private_beneficiary_or_custody")],
    }
    raw = {"kpi_results": [{"kpi_name": "financial_misconduct", "topic": "PRESENT", "events": [event]}]}
    client = Mock()
    client.complete.return_value = LLMCompletionOutput("", raw, ProcessingMetadata(request_status="SUCCESS"))
    result, path = FullConversationKPIValidator(M5Config(results_dir=tmp_path, prompt_version="5.0.0"), client).validate_transcript(transcript)
    item = M5ValidationResult.from_json(path).get_kpi_result("financial_misconduct")
    assert item.verdict == "CONFIRMED_VIOLATION"
    assert any(e.segment_id == 1 for e in item.evidence)
    assert any(e.segment_id == 2 for e in item.counter_evidence)
    assert all(f["value"] == "YES" for f in item.extracted_events[0]["facts"])
    # Keep the client's original extraction available unchanged.
    assert event["facts"][0]["value"] == value

    event["unresolved_facts"] = ["Is the recipient acting under an official mandate?"]
    result, _ = FullConversationKPIValidator(M5Config(results_dir=tmp_path, prompt_version="5.0.0"), client).validate_transcript(transcript, overwrite=True)
    item = result.get_kpi_result("financial_misconduct")
    assert item.verdict == "INSUFFICIENT_EVIDENCE" and item.counter_evidence
    assert "official mandate" in item.explanation


@pytest.mark.parametrize("value", [False, "false", " FALSE ", "NO", "no"])
def test_negative_fact_citations_preserved(tmp_path, value):
    transcript = make_call([("RM", "The fee is the firm's official tariff.")], tmp_path)
    ref = {"segment_id": 0, "speaker_role": "RM", "exact_quote": transcript.segments[0].text}
    event = {"material_conflict": False, "supporting_context": [], "counter_evidence": [],
             "unresolved_facts": [], "facts": [
                 {"name": "rm_proposed", "value": value, "citations": [ref]},
                 {"name": "official_fee_or_mandate_established", "value": "YES", "citations": [ref]},
             ]}
    raw = {"kpi_results": [{"kpi_name": "financial_misconduct", "topic": "PRESENT", "events": [event]}]}
    item = next(r for r in decide(raw, transcript, require_event_context=True)["kpi_results"]
                if r["kpi_name"] == "financial_misconduct")
    assert item["verdict"] == "COMPLIANT"
    assert any(e["evidence_explanation"] == "rm_proposed" for e in item["counter_evidence"])


def test_required_context_and_invalid_counter_quote(tmp_path):
    transcript = make_call([("RM", "Please read me the OTP.")], tmp_path)
    ref = {"segment_id": 0, "speaker_role": "RM", "exact_quote": transcript.segments[0].text}
    event = {"material_conflict": False, "facts": [
        {"name": "rm_requested_or_used_secret", "value": True, "citations": [ref]}]}
    raw = {"kpi_results": [{"kpi_name": "unauthorized_access", "topic": "PRESENT", "events": [event]}]}
    def evaluate():
        return next(r for r in decide(raw, transcript, require_event_context=True)["kpi_results"]
                    if r["kpi_name"] == "unauthorized_access")
    assert evaluate()["verdict"] == "INSUFFICIENT_EVIDENCE"
    event.update(supporting_context=[], counter_evidence=[dict(ref, exact_quote="Invented refusal")], unresolved_facts=[])
    assert evaluate()["verdict"] == "INSUFFICIENT_EVIDENCE"
    event["counter_evidence"] = []
    assert evaluate()["verdict"] == "CONFIRMED_VIOLATION"


def test_review_recovers_indirect_advice_without_topic_keywords(tmp_path):
    line = "कल चाहें तो एबीसी के दस ले लीजिए।"
    transcript = make_call([("RM", line)], tmp_path)
    kpi = "unauthorized_trading"
    first = {"kpi_name": kpi, "topic": "ABSENT", "events": []}
    event = {"description": "Advice about ABC", "material_conflict": False,
             "supporting_context": [], "counter_evidence": [], "unresolved_facts": [],
             "facts": [{"name": "recommendation_or_deferred_only", "value": "YES",
                        "citations": [{"segment_id": 0, "speaker_role": "RM", "exact_quote": line}]},
                       {"name": "rm_executed", "value": "NO", "citations": []}]}
    revised = {"kpi_name": kpi, "topic": "PRESENT", "events": [event]}
    client = Mock()
    client.complete.side_effect = [
        LLMCompletionOutput("", {"kpi_results": [row]}, ProcessingMetadata(request_status="SUCCESS"))
        for row in (first, revised)
    ]
    result, _ = FullConversationKPIValidator(M5Config(results_dir=tmp_path, prompt_version="4.3.0"), client).validate_transcript(transcript)
    item = result.get_kpi_result(kpi)
    assert item.verdict == "COMPLIANT"
    assert item.extracted_events[0]["facts"][1]["value"] == "UNKNOWN"
    assert client.complete.call_count == 2
    review_prompt = client.complete.call_args.kwargs["system_prompt"]
    assert "questions_to_recheck" in review_prompt
    assert "Is relevant conduct discussed anywhere" in review_prompt


def test_review_questions_target_missing_beneficiary_without_assuming_one(tmp_path):
    transcript = make_call([("RM", "I recommend investing your capital.")], tmp_path)
    ref = dict(segment_id=0, speaker_role="RM", exact_quote=transcript.segments[0].text)
    event = dict(description="Investment proposal", facts=[
        dict(name="rm_proposed", value="YES", citations=[ref]),
        dict(name="customer_funds_or_profits", value="YES", citations=[ref]),
        dict(name="private_beneficiary_or_custody", value="UNKNOWN", citations=[]),
    ])
    questions = build_review_questions("financial_misconduct", [event], transcript)[0]["questions"]
    assert any(q.startswith("private_beneficiary_or_custody:") for q in questions)
    assert not any(q.startswith("rm_proposed:") for q in questions)
    raw = {"kpi_results": [dict(kpi_name="financial_misconduct", topic="PRESENT", events=[dict(
        event, material_conflict=False, supporting_context=[], counter_evidence=[], unresolved_facts=[]
    )])]}
    item = next(r for r in decide(raw, transcript)["kpi_results"] if r["kpi_name"] == "financial_misconduct")
    assert item["verdict"] == "INSUFFICIENT_EVIDENCE"
