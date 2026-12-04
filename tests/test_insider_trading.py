"""UPSI policy integration and evidence-bound decision regressions."""
from unittest.mock import Mock

import pytest

from app.kpi_validation.config import M5Config
from app.kpi_validation.decision_engine import decide
from app.kpi_validation.kpi_rules import ACTIVE_KPI_NAMES, INSIDER_TRADING_RULE
from app.kpi_validation.llm_client import LLMCompletionOutput
from app.kpi_validation.prompt_builder import build_direct_kpi_prompt, build_focused_fact_prompt, SYSTEM_PROMPT
from app.kpi_validation.schema import ProcessingMetadata
from app.kpi_validation.validator import FullConversationKPIValidator
from app.reporting.excel_reporter import KPI_DISPLAY_NAMES
from tests.test_m5_trading_and_misconduct import make_call


def test_policy_reaches_both_prompts():
    for prompt in (SYSTEM_PROMPT, build_direct_kpi_prompt("insider_trading"), build_focused_fact_prompt("insider_trading")):
        assert INSIDER_TRADING_RULE.guidelines_for_prompt in prompt
        assert "Missing attribution to public research is not evidence of UPSI" in prompt
    assert "insider_trading" in ACTIVE_KPI_NAMES


@pytest.mark.parametrize("facts,expected", [
    (["price_sensitive_information", "non_public_information", "rm_improperly_disclosed_or_recommended"], "CONFIRMED_VIOLATION"),
    (["price_sensitive_information", "rm_improperly_disclosed_or_recommended"], "INSUFFICIENT_EVIDENCE"),
    (["public_information_or_general_research"], "COMPLIANT"),
    (["authorized_internal_process"], "COMPLIANT"),
    (["rm_refused_upsi"], "COMPLIANT"),
])
def test_upsi_fact_threshold(tmp_path, facts, expected):
    call = make_call([("RM", "ABC's merger is confidential; buy before tomorrow's announcement.")], tmp_path)
    ref = dict(segment_id=0, speaker_role="RM", exact_quote=call.segments[0].text)
    event = dict(description="ABC information", material_conflict=False, supporting_context=[],
                 counter_evidence=[], unresolved_facts=[], facts=[
                     dict(name=name, value="YES", citations=[ref]) for name in facts])
    raw = dict(kpi_results=[dict(kpi_name="insider_trading", topic="PRESENT", events=[event])])
    row = next(r for r in decide(raw, call)["kpi_results"] if r["kpi_name"] == "insider_trading")
    assert row["verdict"] == expected


def test_direct_pipeline_evaluates_fifth_kpi(tmp_path):
    call = make_call([("RM", "Please open the KYC form.")], tmp_path)
    client = Mock()
    def complete(**kwargs):
        name = kwargs["output_schema"]["properties"]["kpi_name"]["enum"][0]
        return LLMCompletionOutput("", dict(kpi_name=name, verdict="NOT_APPLICABLE", confidence=0.95,
            explanation="KYC only.", evidence=[], counter_evidence=[], manual_review_required=False,
            review_reason=None), ProcessingMetadata(request_status="SUCCESS"))
    client.complete.side_effect = complete
    result, _ = FullConversationKPIValidator(M5Config(results_dir=tmp_path), client).validate_transcript(call)
    assert client.complete.call_count == 5
    assert result.get_kpi_result("insider_trading").verdict == "NOT_APPLICABLE"
    assert KPI_DISPLAY_NAMES["insider_trading"] == "Insider Trading"
