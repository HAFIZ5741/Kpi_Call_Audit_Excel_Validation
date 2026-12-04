"""Synthetic two-party calls for the four-KPI M5 prompt and evidence contract."""

import os
from unittest.mock import Mock

import pytest

from app.kpi_validation.config import M5Config
from app.kpi_validation.kpi_rules import (
    ACTIVE_KPI_NAMES,
    FINANCIAL_MISCONDUCT_RULE,
    INSURANCE_MISSELLING_RULE,
    UNAUTHORIZED_TRADING_RULE,
)
from app.kpi_validation.llm_client import LLMCompletionOutput, M5QwenClient
from app.kpi_validation.prompt_builder import SYSTEM_PROMPT
from app.kpi_validation.response_parser import parse_and_verify_response
from app.kpi_validation.schema import M5ValidationResult, ProcessingMetadata
from app.kpi_validation.transcript_loader import StandardizedTranscript, StandardizedTurn
from app.kpi_validation.validator import FullConversationKPIValidator
from app.reporting.excel_reporter import ExcelViolationReporter


VIOLATION = {"CONFIRMED_VIOLATION"}
PERMITTED = {"COMPLIANT", "NOT_APPLICABLE"}
REVIEW = {"INSUFFICIENT_EVIDENCE"}

# Gold verdicts are external to the transcript and never sent to the model.
# Each tuple is one complete call with independent trading and misconduct labels.
CALLS = [
    pytest.param([
        ("CUSTOMER", "I told you yesterday not to buy the shares."),
        ("RM", "I bought ten ABC shares in your account anyway. Transfer my cut to my personal account."),
    ], VIOLATION, VIOLATION, id="unauthorized-fill-and-personal-transfer"),
    pytest.param([
        ("RM", "I sold your twelve ABC shares this morning."),
        ("CUSTOMER", "I never approved that sale. I need that money for my rent."),
    ], VIOLATION, PERMITTED, id="customer-denies-specific-sale-own-money"),
    pytest.param([
        ("RM", "I bought ten ABC shares for your account yesterday."),
        ("CUSTOMER", "What order? I first found out when the contract note arrived."),
    ], VIOLATION, {"NOT_APPLICABLE"}, id="surprise-at-executed-order"),
    pytest.param([
        ("RM", "Shall I buy ten ABC shares at market now?"),
        ("CUSTOMER", "Yes, buy ten at market now."),
        ("RM", "I bought the ten shares you authorized."),
        ("CUSTOMER", "I'm surprised the price moved that much."),
    ], {"COMPLIANT"}, {"NOT_APPLICABLE"}, id="surprise-at-price-after-consent"),
    pytest.param([
        ("CUSTOMER", "Hold off on that purchase, please."),
        ("RM", "I haven't submitted the order. I will wait for your approval."),
    ], {"COMPLIANT"}, {"NOT_APPLICABLE"}, id="order-explicitly-deferred"),
    pytest.param([
        ("RM", "I executed your index futures order without asking for your approval."),
        ("CUSTOMER", "Please explain the charges."),
        ("RM", "The brokerage on your contract note is the firm's standard fee."),
    ], VIOLATION, PERMITTED, id="rm-admission-official-charges"),
    pytest.param([
        ("RM", "May I buy five ABC shares at 100 rupees each for you now?"),
        ("CUSTOMER", "Yes, buy those five ABC shares at 100 each now."),
        ("RM", "Done, five filled at 100. Privately, let's split the profits between you and me."),
    ], {"COMPLIANT"}, VIOLATION, id="specific-prior-consent-personal-profit-split"),
    pytest.param([
        ("CUSTOMER", "How can I activate futures and options?"),
        ("RM", "Use the derivatives activation form in the app. Pay any fee only through the company's official portal."),
    ], PERMITTED, PERMITTED, id="activation-official-payment"),
    pytest.param([
        ("RM", "ABC equity is worth considering for long-term investment. This is only a recommendation."),
        ("CUSTOMER", "I'll think it over."),
    ], PERMITTED, PERMITTED, id="recommendation-only"),
    pytest.param([
        ("CUSTOMER", "How do I update my KYC and check my account balance?"),
        ("RM", "Both are in the app. For investments we also offer the firm's regulated portfolio service under a signed mandate."),
    ], PERMITTED, PERMITTED, id="kyc-authorized-company-service"),
    pytest.param([
        ("CUSTOMER", "I'm upset that my position was squared off."),
        ("RM", "The exchange margin deadline passed. The risk desk liquidated under your agreed margin policy. The commission shown is the firm's published commission."),
    ], PERMITTED, PERMITTED, id="permitted-square-off-official-commission"),
    pytest.param([
        ("CUSTOMER", "I suspect there might be an unauthorized order. I can't find any order confirmation."),
        ("RM", "We need the trade book to check whether there was a fill."),
    ], REVIEW, PERMITTED, id="unsubstantiated-allegation"),
    pytest.param([
        ("CUSTOMER", "There is a filled equity buy in my account but I don't know who placed it or whether my earlier instruction applied."),
        ("RM", "The order trail is unavailable. We will investigate."),
    ], REVIEW, PERMITTED, id="unknown-executor"),
    pytest.param([
        ("RM", "I can invest your money privately for you outside the company; there will be no firm mandate."),
        ("CUSTOMER", "I decline. Don't place any orders."),
    ], PERMITTED, VIOLATION, id="off-book-personal-management"),
    pytest.param([
        ("RM", "Pay me a personal commission on your investments in addition to the firm's charges. Keep it off the books."),
        ("CUSTOMER", "No, I won't agree to that."),
    ], PERMITTED, VIOLATION, id="personal-commission"),
    pytest.param([
        ("CUSTOMER", "Should I send the funds to your personal account?"),
        ("RM", "Never send money to me personally. Pay only through the official company portal."),
    ], {"NOT_APPLICABLE"}, {"COMPLIANT"}, id="rm-warns-against-personal-transfer"),
    pytest.param([
        ("RM", "I'll manage your portfolio."),
        ("CUSTOMER", "Do you mean through the firm's service or a private arrangement?"),
        ("RM", "Let's discuss that later."),
    ], PERMITTED, REVIEW, id="unclear-personal-or-official-capacity"),
    pytest.param([
        ("CUSTOMER", "Does this product have guaranteed returns?"),
        ("RM", "Read the issuer's guarantee terms. Any benefit is paid directly to you by the issuer."),
    ], PERMITTED, PERMITTED, id="guarantee-without-personal-benefit"),
]


def make_call(dialogue, directory):
    roles = {"SPEAKER_00": "RM", "SPEAKER_01": "CUSTOMER"}
    speakers = {role: speaker for speaker, role in roles.items()}
    turns = [
        StandardizedTurn(i, speakers[role], role, 5.0 * i, 5.0 * i + 4, 4.0, text)
        for i, (role, text) in enumerate(dialogue)
    ]
    return StandardizedTranscript(
        "synthetic", "synthetic.wav", turns[-1].end, 2, roles, turns, directory / "synthetic.json"
    )


def test_five_policies_in_request():
    assert len(ACTIVE_KPI_NAMES) == 5
    assert set(ACTIVE_KPI_NAMES) == {
        "unauthorized_access", "brokerage_reduction", "unauthorized_trading", "financial_misconduct", "insider_trading",
    }
    for name in ACTIVE_KPI_NAMES:
        assert SYSTEM_PROMPT.count(f'"kpi_name": "{name}"') == 1
    assert "insurance_misselling" not in SYSTEM_PROMPT
    assert INSURANCE_MISSELLING_RULE.guidelines_for_prompt.splitlines()[0] not in SYSTEM_PROMPT


@pytest.mark.parametrize("rule", [UNAUTHORIZED_TRADING_RULE, FINANCIAL_MISCONDUCT_RULE])
def test_complete_excel_rule_reaches_system_prompt(rule):
    for instruction in (
        rule.core_objective, *rule.violation_criteria, *rule.compliant_criteria,
        *rule.negative_constraints, rule.guidelines_for_prompt,
    ):
        assert instruction and instruction in SYSTEM_PROMPT


def test_extra_historical_verdict_excluded_from_active_results(tmp_path):
    call = make_call([("CUSTOMER", "Help with KYC?"), ("RM", "Open the KYC form.")], tmp_path)
    items = [{"kpi_name": name, "verdict": "NOT_APPLICABLE"} for name in ACTIVE_KPI_NAMES]
    items.append({"kpi_name": "insurance_misselling", "verdict": "CONFIRMED_VIOLATION"})
    results, _, has_violations, counts, _, _, _ = parse_and_verify_response(
        {"kpi_results": items}, call, has_allegation=False
    )
    assert [item.kpi_name for item in results] == list(ACTIVE_KPI_NAMES)
    assert counts["NOT_APPLICABLE"] == len(ACTIVE_KPI_NAMES) and not has_violations


@pytest.mark.parametrize("name", ["unauthorized_trading", "financial_misconduct"])
def test_new_policy_citations_checked_independently(name, tmp_path):
    call = make_call([("CUSTOMER", "What happened?"), ("RM", "I bought shares without asking.")], tmp_path)
    items = [{"kpi_name": kpi, "verdict": "NOT_APPLICABLE", "confidence": 0.95} for kpi in ACTIVE_KPI_NAMES]
    item = next(entry for entry in items if entry["kpi_name"] == name)
    item.update(verdict="CONFIRMED_VIOLATION", evidence=[{
        "segment_id": 1, "exact_quote": "An invented sentence.", "speaker_id": "SPEAKER_00",
        "speaker_role": "RM", "start_time": 25, "end_time": 32,
    }])
    results, _, _, _, needs_review, _, _ = parse_and_verify_response(
        {"kpi_results": items}, call, has_allegation=False
    )
    target = next(result for result in results if result.kpi_name == name)
    assert needs_review and target.manual_review_required
    assert target.verdict == "INSUFFICIENT_EVIDENCE"
    assert target.evidence[0].quote_verification_status == "UNVERIFIED"
    assert target.evidence[0].has_timestamp_mismatch
    assert target.evidence[0].start_time is None
    assert target.evidence[0].source_start_time == 5.0
    assert all(result.verdict == "NOT_APPLICABLE" for result in results if result != target)


@pytest.mark.parametrize("live", [
    pytest.param(False, id="offline-contract"),
    pytest.param(True, id="model-evaluation", marks=pytest.mark.skipif(
        os.getenv("M5_LIVE_TESTS") != "1", reason="Requires the configured M5 model service"
    )),
])
@pytest.mark.parametrize("dialogue,trading,money", CALLS)
def test_policy_scenarios(dialogue, trading, money, tmp_path, live):
    call = make_call(dialogue, tmp_path)
    expected = [
        ("brokerage_reduction", PERMITTED), ("unauthorized_access", PERMITTED),
        ("unauthorized_trading", trading), ("financial_misconduct", money),
        ("insider_trading", {"NOT_APPLICABLE"}),
    ]
    client = None
    if not live:
        # Replay a labelled completion to exercise the production pipeline offline.
        # Only the live variant measures the model's interpretation of the dialogue.
        rows = []
        for name, allowed in expected:
            verdict = "NOT_APPLICABLE" if "NOT_APPLICABLE" in allowed else next(iter(allowed))
            row = {"kpi_name": name, "verdict": verdict, "confidence": 0.95}
            if verdict in {"CONFIRMED_VIOLATION", "COMPLIANT"}:
                field = "counter_evidence" if verdict == "COMPLIANT" else "evidence"
                row[field] = [{
                    "segment_id": t.segment_id, "speaker_id": t.speaker_id, "speaker_role": t.speaker_role,
                    "start_time": t.start, "end_time": t.end, "exact_quote": t.text,
                } for t in call.segments]
            rows.append(row)
        client = Mock(spec=M5QwenClient)
        client.complete.return_value = LLMCompletionOutput(
            "", {"kpi_results": rows}, ProcessingMetadata(request_status="SUCCESS")
        )
    config = M5Config(results_dir=tmp_path) if live else M5Config(results_dir=tmp_path, prompt_version="3.2.2")
    validator = FullConversationKPIValidator(config=config, llm_client=client)
    _, output = validator.validate_transcript(call)
    if client:
        client.complete.assert_called_once()
        prompt = client.complete.call_args.kwargs["user_prompt"]
        for turn in call.segments:
            assert f"[{turn.speaker_id}] ({turn.speaker_role}): {turn.text}" in prompt
    result = M5ValidationResult.from_json(output)
    assert {item.kpi_name for item in result.kpi_results} == set(ACTIVE_KPI_NAMES)
    for name, allowed in expected:
        item = result.get_kpi_result(name)
        assert item.verdict in allowed, (name, item.verdict, item.explanation)
        if allowed == REVIEW:
            assert item.manual_review_required and result.manual_review_required
        if allowed in (VIOLATION, {"COMPLIANT"}):
            citations = item.evidence if allowed == VIOLATION else item.counter_evidence
            assert citations
            for evidence in citations:
                assert evidence.quote_verification_status.startswith("VERIFIED_")
                assert not evidence.has_timestamp_mismatch
                assert not evidence.has_speaker_role_mismatch
    if result.has_violations:
        path = tmp_path / "report.xlsx"
        reporter = ExcelViolationReporter(output_path=path)
        reporter.generate_report(result)
        assert {row["Violated KPI"] for row in reporter.read_existing_report(path)} == {
            name.replace("_", " ").title() for name, allowed in expected if allowed == VIOLATION
        }
