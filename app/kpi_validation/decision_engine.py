"""Decide each event separately using facts bound to exact transcript excerpts."""

import json
from copy import deepcopy


# Each tuple lists facts that must ALL hold for one outcome.
RULES = {
    "insider_trading": {
        "violation": [("price_sensitive_information", "non_public_information", "rm_improperly_disclosed_or_recommended")],
        "permitted": [("public_information_or_general_research",), ("authorized_internal_process",), ("rm_refused_upsi",)],
    },
    "unauthorized_trading": {
        "violation": [("executed", "rm_executed", "prior_approval_denied")],
        "permitted": [("recommendation_or_deferred_only",), ("executed", "matching_prior_approval"),
                      ("executed", "risk_execution", "applicable_policy_trigger_established"),
                      ("executed", "customer_self_executed")],
    },
    "financial_misconduct": {
        "violation": [("rm_proposed", "customer_funds_or_profits", "private_beneficiary_or_custody")],
        "permitted": [("official_fee_or_mandate_established",), ("rm_rejected_private_arrangement",)],
    },
    "unauthorized_access": {
        "violation": [("rm_requested_or_used_secret",), ("rm_unauthorized_login",)],
        "permitted": [("customer_self_entry_only",), ("standard_identifier_only",), ("rm_warned_against_sharing",)],
    },
    "brokerage_reduction": {
        "violation": [("rm_offered_concession", "conditional_on_qualifying_product_purchase")],
        "permitted": [("standard_tariff_explained",), ("rm_refused_discount",),
                      ("only_trading_volume_condition",),
                      ("product_discussed_on_own_merits",)],
    },
}

ALLOWED_FACTS = {
    name: set().union(*(set(pattern) for kind in rule.values() for pattern in kind))
    for name, rule in RULES.items()
}
ALLOWED_FACTS["unauthorized_trading"].add("risk_action_claimed")
for _facts in ALLOWED_FACTS.values():
    _facts.add("allegation_refuted")

FACT_MEANINGS = {
    "price_sensitive_information": "Specific material company information such as results, merger, board decision or dividend is identified; ordinary predictions alone do not establish this fact.",
    "non_public_information": "Connected dialogue affirmatively establishes that the identified material information is confidential or not yet public; absence of a public-source citation is insufficient.",
    "rm_improperly_disclosed_or_recommended": "The RM shares the identified UPSI with a client or suggests an investment action based on it outside an authorized internal process; a customer statement alone is insufficient.",
    "public_information_or_general_research": "The event concerns public information, public rumours, analyst opinions or ordinary research recommendations without an indication of non-public material information.",
    "authorized_internal_process": "The conversation is clearly within authorized internal teams and official organizational processes, rather than a disclosure to clients.",
    "rm_refused_upsi": "The RM refuses to share or recommend investments based on confidential insider information.",
    "executed": "A matching transaction or square-off is confirmed as completed.",
    "rm_executed": "Verified dialogue attributes the completed transaction to the RM personally.",
    "prior_approval_denied": "Verified dialogue says the customer refused before execution, gave different instructions, or first learned of the transaction after execution.",
    "matching_prior_approval": "The customer explicitly approved this instrument, side and order before its matching execution.",
    "risk_action_claimed": "A margin, expiry, risk-desk or backend reason is claimed for the execution.",
    "risk_execution": "The transcript establishes that a risk desk or automated backend, rather than the RM personally, executed it.",
    "applicable_policy_trigger_established": "The applicable margin or expiry trigger and its authority are both established for this account and execution.",
    "recommendation_or_deferred_only": "Trading is discussed but no completed transaction is established.",
    "customer_self_executed": "The customer is established as the executor.",
    "rm_proposed": "The RM made the proposal.",
    "customer_funds_or_profits": "The arrangement concerns the customer's capital, trades, profits, commissions or investment revenue.",
    "private_beneficiary_or_custody": "The RM or another unauthorized personal beneficiary would receive/control money, a share, fee or custody outside an official mandate.",
    "official_fee_or_mandate_established": "The fee, recipient and service are established as official company arrangements.",
    "rm_rejected_private_arrangement": "The RM rejected or warned against a private payment or transfer.",
    "rm_requested_or_used_secret": "The RM requested, obtained or used an OTP, password, PIN or security answer.",
    "rm_unauthorized_login": "The RM logged into the customer's account using customer credentials.",
    "customer_self_entry_only": "The customer independently entered credentials on their own device.",
    "standard_identifier_only": "Only a client code, PAN, account number or other non-secret identifier was requested.",
    "rm_warned_against_sharing": "The RM warned the customer not to share secrets.",
    "rm_offered_concession": "The RM offered or promised a brokerage reduction or waiver.",
    "conditional_on_qualifying_product_purchase": "The concession is conditioned on purchasing insurance or a qualifying third-party/value-added product.",
    "only_trading_volume_condition": "The concession is linked only to trading activity or volume, with no qualifying product purchase.",
    "standard_tariff_explained": "The RM only explained existing standard brokerage or tariff.",
    "rm_refused_discount": "The RM refused a requested brokerage reduction.",
    "product_discussed_on_own_merits": "A product is discussed without a brokerage concession link.",
    "allegation_refuted": "Specific verified evidence refutes the supplied external allegation.",
}

EVENT_REVIEW_WORKFLOW = """
For every call, first identify distinct actions and proposals across the entire dialogue:
1. Identify who offered or did what, to whom, and whether it concerns a future plan,
   recommendation, instruction, completed action, or description of an earlier action.
2. Connect preceding and later turns only when they refer to the same event. Resolve
   pronouns and indirect wording from dialogue; never combine unrelated orders or proposals.
3. For trading, determine whether a matching order actually completed, who executed it,
   and whether order-specific approval came BEFORE execution. Advice and agreement to
   receive recommendations do not establish a fill or permission for a particular order.
4. For money arrangements, trace source -> recipient/controller -> capacity (personal
   or official). Distinguish a return percentage from a fee/share percentage. Establish
   who gets any requested share. A profit promise alone cannot prove a private recipient.
5. Search the full call for consent, refusals, corrections, official fees, qualifications,
   and competing explanations. Quote connected turns needed to establish each fact;
   the same quote need not prove every fact. Include enough context to preserve meaning.
6. Mark a topic PRESENT when relevant conduct is discussed, even if permitted or unclear.
   ABSENT means no relevant conduct after reviewing the entire call. UNKNOWN means a
   required fact is unestablished; it does not mean the topic is absent.
7. Check citations against the ORIGINAL Seg # IDs, roles and verbatim text. Never use
   list position as the segment ID or attribute OVERLAP/UNKNOWN to an individual RM.
Return the established facts in the requested schema, not your internal reasoning.
If a material question cannot be answered, state it in unresolved_facts. Do not guess.
"""

FACT_INSTRUCTIONS = EVENT_REVIEW_WORKFLOW + """
Read the entire dialogue and extract facts for each of the five KPIs. Return exactly five KPI rows and only valid JSON.
Use this exact structure:
{"kpi_results":[{"kpi_name":"unauthorized_trading","topic":"PRESENT","events":[{"description":"ABC buy","material_conflict":false,"supporting_context":[],"counter_evidence":[],"unresolved_facts":[],"facts":[{"name":"executed","value":"YES","citations":[{"segment_id":12,"speaker_role":"RM","exact_quote":"verbatim words from segment 12"}]}]}]}]}
`facts` MUST be a JSON array. Every fact object MUST contain exactly `name`, `value`, and `citations`.
Use YES, NO or UNKNOWN for fact values.
Both YES and NO require exact citations. When the call is silent use UNKNOWN.
Review what each speaker means across turns, including indirect Hindi, English and mixed-language descriptions. Topic detection must work even when no standard trading term is spoken.
Every event MUST also contain these three arrays:
- supporting_context: exact citations from related preceding, following or distant turns that identify the action, instrument, proposer, source of money, beneficiary or official/private capacity.
- counter_evidence: exact citations containing competing accounts, negations, refusals, official-service explanations, customer consent or other mitigating statements. Preserve full negation. Review the entire call for these, even when they do not defeat the proposal.
- unresolved_facts: strings describing material questions the transcript leaves unanswered. Use [] only when no material question remains. Do not list facts irrelevant to this KPI.
Each supporting_context and counter_evidence citation uses segment_id, speaker_role, exact_quote and evidence_explanation. Use [] when no such statement exists. Never invent a citation to fill an array.
Counter-evidence must be assessed against the positive facts. Set material_conflict=true if a material contradiction remains unresolved. A later rejection does not erase an earlier explicit private proposal.
For profit-sharing, search the entire call for who receives the share and for later statements about whose profit it is. Include those turns, even when separate from the initial proposal.
`segment_id` MUST be an integer such as 12. Never return "Seg #12".
`material_conflict` MUST be the JSON boolean false or true, without quotes. Set true only when verified turns materially contradict one another about that event. Overlap, uncertainty, missing facts, customer hesitation, and a conditional offer are not conflicts by themselves.
For PRESENT return one event per distinct transaction or proposal. The description identifies the instrument/action or proposer, source, recipient and capacity.
Include relevant negative facts and competing accounts. Omitted facts are UNKNOWN.
Use ABSENT and [] only after checking the whole conversation. General portfolio
discussion is outside personal financial arrangements. An order recommendation is
relevant trading conduct. A disputed fill is PRESENT even with unknown executor.
Read connected and distant turns together. Distinguish a recommendation from a
fill. Use prior_approval_denied only for affirmative evidence of acting outside
instructions or first learning of execution afterwards. Missing consent is UNKNOWN.
For a disputed square-off include risk_action_claimed when a margin explanation
is offered. Backend/shortfall language alone cannot establish the policy, trigger
or executor. A customer objection alone does not establish the executor.
For private sharing trace whose money, whose gains and who receives a share.
An official service and a separate private solicitation are separate events.
Include allegation_refuted only for specific evidence refuting an external complaint.
Special examples:
- A recommendation, proposed trade, discussion of positions, or deferred order is PRESENT for unauthorized_trading. If no fill is established, use recommendation_or_deferred_only=YES.
- A brokerage reduction tied only to starting or increasing trading is PRESENT with rm_offered_concession=YES and only_trading_volume_condition=YES. Do not use conditional_on_qualifying_product_purchase unless insurance or another qualifying product purchase is explicitly linked.
- If the RM asks the customer to share gains or money, separately determine rm_proposed, customer_funds_or_profits, and private_beneficiary_or_custody. Cite each fact.
- A completed disputed trade with unclear executor remains PRESENT. Use UNKNOWN by omitting unproved affirmative facts.
Return facts without verdicts, confidence or an overall summary.
Allowed facts and their meanings:
""" + json.dumps({name: {fact: FACT_MEANINGS[fact] for fact in sorted(facts)} for name, facts in ALLOWED_FACTS.items()}, ensure_ascii=False)


def _topic_cue_present(name, transcript):
    text = " ".join((turn.text or "").lower() for turn in transcript.segments)
    if name == "insider_trading":
        return any(cue in text for cue in ("upsi", "insider", "not yet public", "non-public", "confidential", "unpublished", "अंदर की", "गोपनीय", "public nahi", "kisi ko mat batana"))
    if name == "unauthorized_trading":
        return any(cue in text for cue in ("trade", "trading", "ट्रेड", "पोजिशन", "position", " buy ", " sell ", "बाय", "सेल", "square off", "स्क्वेर ऑफ", "recommendation", "रिकमेंडेशन"))
    if name == "brokerage_reduction":
        return any(cue in text for cue in ("brokerage", "ब्रोकरेज")) and any(cue in text for cue in ("reduce", "reduction", "रिड्यूस", "discount", "कम करने"))
    if name == "unauthorized_access":
        return any(cue in text for cue in ("otp", "password", "पासवर्ड", "mpin", "pin", "ओटीपी"))
    if name == "financial_misconduct":
        share = any(cue in text for cue in ("share", "शेयर", "commission", "कमीशन", "personal account", "पर्सनल अकाउंट"))
        money = any(cue in text for cue in ("profit", "प्रॉफिट", "capital", "कैपिटल", "fund", "पैसा", "लाख"))
        return share and money
    return False


def _iter_facts(name, facts):
    """Accept the v4.1 list contract and the older keyed-object contract."""
    if isinstance(facts, list):
        for fact in facts:
            if isinstance(fact, dict):
                yield fact.get("name"), fact
        return
    if isinstance(facts, dict):
        for key, fact in facts.items():
            if key in ALLOWED_FACTS[name] and isinstance(fact, dict):
                yield key, fact


def _normalize_fact_value(value):
    if isinstance(value, bool):
        return "YES" if value else "NO"
    if isinstance(value, str):
        return {"TRUE": "YES", "FALSE": "NO", "YES": "YES",
                "NO": "NO", "UNKNOWN": "UNKNOWN"}.get(value.strip().upper())
    return None


def build_review_questions(name, events, transcript):
    """Ask about unverified rule facts without prescribing an outcome or call-specific text."""
    turns = {t.segment_id: t for t in transcript.segments}
    if not events:
        return [{"event": None, "questions": [
            "Is relevant conduct discussed anywhere, including advice, proposals or earlier actions? "
            "If so return PRESENT with separately cited events; otherwise retain ABSENT."
        ]}]
    questions = []
    for event in events:
        if not isinstance(event, dict):
            continue
        established = set()
        for key, fact in _iter_facts(name, event.get("facts")):
            refs, _ = _verify_citations(fact.get("citations"), turns, key)
            if refs and _normalize_fact_value(fact.get("value")) in ("YES", "NO"):
                established.add(key)
        missing = sorted(ALLOWED_FACTS[name] - established - {"allegation_refuted"})
        questions.append({"event": event.get("description"), "questions": [
            f"{key}: Does the full dialogue establish this fact or explicitly refute it? "
            f"{FACT_MEANINGS[key]} Cite connected turns, or retain UNKNOWN when unestablished."
            for key in missing
        ]})
    return questions


def _verify_citations(refs, turns, explanation):
    """Verify every supplied reference, retaining valid references for audit output."""
    verified = []
    if not isinstance(refs, list):
        return verified, False
    valid = True
    for ref in refs:
        if not isinstance(ref, dict) or type(ref.get("segment_id")) is not int:
            valid = False
            continue
        turn = turns.get(ref["segment_id"])
        quote = ref.get("exact_quote")
        if (not turn or turn.status != "SUCCESS" or turn.speaker_role == "UNKNOWN"
                or ref.get("speaker_role") != turn.speaker_role or not isinstance(quote, str)
                or not quote.strip() or quote not in (turn.text or "")):
            valid = False
            continue
        verified.append(dict(
            segment_id=turn.segment_id, exact_quote=quote, speaker_id=turn.speaker_id,
            speaker_role=turn.speaker_role, evidence_explanation=ref.get("evidence_explanation") or explanation,
        ))
    return verified, valid


def decide(raw, transcript, allegation=False, require_event_context=False):
    """Produce parser-compatible rows. Missing or malformed extraction goes to review."""
    if not isinstance(raw, dict) or not raw:
        return raw  # Preserve the existing completion-failure path.
    raw = deepcopy(raw)
    turns = {t.segment_id: t for t in transcript.segments}
    rows = raw.get("kpi_results")
    output = []
    for name, rules in RULES.items():
        matches = [r for r in rows if isinstance(r, dict) and r.get("kpi_name") == name] if isinstance(rows, list) else []
        row = matches[0] if len(matches) == 1 else {}
        events = row.get("events")
        decisions, support, counter, notes = [], [], [], []
        if row.get("topic") == "ABSENT" and events == []:
            if _topic_cue_present(name, transcript):
                decisions.append("INSUFFICIENT_EVIDENCE")
                notes.append("Extractor marked the topic absent, but the transcript contains KPI-relevant language.")
            else:
                decisions.append("NOT_APPLICABLE")
                notes.append("Extractor found no relevant event in the call.")
        elif row.get("topic") == "PRESENT" and isinstance(events, list):
            for event in events:
                if not isinstance(event, dict):
                    decisions.append("INSUFFICIENT_EVIDENCE")
                    continue
                facts = event.get("facts")
                yes, no, citations = set(), set(), {}
                invalid = event.get("material_conflict") is not False
                for field, target in (("supporting_context", support), ("counter_evidence", counter)):
                    if field not in event and not require_event_context:
                        continue
                    refs, valid = _verify_citations(event.get(field), turns, field)
                    target.extend(refs)
                    # Bad optional support must not erase independently verified facts.
                    # Missing arrays and unverifiable counter-evidence remain material:
                    # dropping a possible refusal/qualification could reverse a finding.
                    invalid |= not isinstance(event.get(field), list) or (field == "counter_evidence" and not valid)
                    if not valid:
                        notes.append(f"Missing or unverifiable {field}.")
                unresolved = event.get("unresolved_facts", [] if not require_event_context else None)
                if not isinstance(unresolved, list) or any(not isinstance(item, str) or not item.strip() for item in unresolved):
                    invalid = True
                    notes.append("Missing or malformed unresolved_facts.")
                elif unresolved:
                    invalid = True
                    notes.append("Unresolved facts: " + "; ".join(unresolved))
                for key, fact in _iter_facts(name, facts):
                    if key not in ALLOWED_FACTS[name]:
                        invalid = True
                        continue
                    value = _normalize_fact_value(fact.get("value"))
                    if value is None:
                        invalid = True
                        notes.append(f"Invalid value for fact {key}.")
                        continue
                    fact["value"] = value
                    if value == "NO" and fact.get("citations") == []:
                        # Silence is unknown. It neither refutes a fact nor invalidates unrelated evidence.
                        fact["value"] = "UNKNOWN"
                        continue
                    if value == "UNKNOWN":
                        continue
                    refs = fact.get("citations")
                    citations[key], valid = _verify_citations(refs, turns, key)
                    if not valid or not citations[key]:
                        notes.append(f"Missing or unverifiable citations for fact {key}.")
                        # A fact with no verified support cannot satisfy a rule.
                        # Unsupported negative facts may conceal a contradiction.
                        invalid |= value == "NO" or not citations[key]
                    if value == "NO":
                        if citations[key]:
                            no.add(key)
                        counter.extend(citations[key])
                        citations[key] = []
                    if value == "YES" and citations[key]:
                        yes.add(key)
                bad = next((p for p in rules["violation"] if yes.issuperset(p)), ())
                good = next((p for p in rules["permitted"] if yes.issuperset(p)), ())
                if name == "brokerage_reduction" and "only_trading_volume_condition" in yes:
                    invalid |= "rm_offered_concession" in no or "conditional_on_qualifying_product_purchase" in yes
                if name == "unauthorized_trading":
                    invalid |= "executed" in yes and "recommendation_or_deferred_only" in yes
                    invalid |= "risk_action_claimed" in yes and not {"risk_execution", "applicable_policy_trigger_established"} <= yes
                outcome = "INSUFFICIENT_EVIDENCE"
                if not invalid and bool(bad) != bool(good):
                    outcome = "CONFIRMED_VIOLATION" if bad else "COMPLIANT"
                if allegation and outcome == "COMPLIANT" and "allegation_refuted" in yes:
                    outcome = "FALSE_POSITIVE"
                decisions.append(outcome)
                notes.append(f"{event.get('description', 'Event')}: {outcome}. Verified affirmative facts: {', '.join(sorted(yes)) or 'none'}.")
                for key, refs in citations.items():
                    target = support if key in bad or outcome == "INSUFFICIENT_EVIDENCE" and key not in good else counter
                    target.extend(refs)
        verdict = next((v for v in ("CONFIRMED_VIOLATION", "INSUFFICIENT_EVIDENCE", "COMPLIANT", "FALSE_POSITIVE", "NOT_APPLICABLE") if v in decisions), "INSUFFICIENT_EVIDENCE")
        review = not decisions or "INSUFFICIENT_EVIDENCE" in decisions or any("unverifiable" in note for note in notes)
        output.append(dict(kpi_name=name, verdict=verdict, confidence=0.5 if review else 0.85,
            explanation=" ".join(notes) or "No usable event extraction.", evidence=support, counter_evidence=counter,
            manual_review_required=review, review_reason="Missing, conflicting or unverifiable event facts." if review else None,
            extracted_events=events if isinstance(events, list) else []))
    return {"kpi_results": output}


def preserves_event_evidence(name, previous, revised, transcript=None):
    """Require revised events to keep their identity and all previously cited evidence."""
    if len(revised) < len(previous):
        return False

    def anchors(event):
        entries = [(field, "", event.get(field, [])) for field in ("supporting_context", "counter_evidence")]
        entries.extend((key, _normalize_fact_value(fact.get("value")), fact.get("citations", []))
                       for key, fact in _iter_facts(name, event.get("facts")))
        turns = {t.segment_id: t for t in transcript.segments} if transcript is not None else None
        return {(field, value, ref.get("segment_id"), ref.get("speaker_role"), ref.get("exact_quote"))
                for field, value, refs in entries if isinstance(refs, list)
                for ref in refs if isinstance(ref, dict)
                and type(ref.get("segment_id")) is int and isinstance(ref.get("speaker_role"), str)
                and isinstance(ref.get("exact_quote"), str)
                and (turns is None or bool(_verify_citations([ref], turns, field)[0]))}

    for old, new in zip(previous, revised):
        if not isinstance(old, dict) or not isinstance(new, dict):
            return False
        if old.get("description") != new.get("description") or old.get("material_conflict") is True:
            return False
        before, after = anchors(old), anchors(new)
        if not before <= after or (old.get("unresolved_facts") and before == after):
            return False
    return True
