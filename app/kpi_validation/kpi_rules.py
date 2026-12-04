"""
Compliance KPI Rules and Evaluation Standards for HDFC Securities Call Audit.

Defines the exact criteria, compliant scenarios, violation thresholds, and negative constraints
for current and historical M5 KPIs:
1. Brokerage Reduction (brokerage_reduction)
2. Unauthorized Access (unauthorized_access)
3. Unauthorized Trading (unauthorized_trading)
4. Financial Misconduct (financial_misconduct)
5. Insider Trading / UPSI (insider_trading)
Historical: Insurance Misselling (insurance_misselling)
"""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class KPIRuleDefinition:
    kpi_name: str
    display_title: str
    core_objective: str
    violation_criteria: List[str]
    compliant_criteria: List[str]
    negative_constraints: List[str]
    guidelines_for_prompt: str


BROKERAGE_REDUCTION_RULE = KPIRuleDefinition(
    kpi_name="brokerage_reduction",
    display_title="KPI 1: Brokerage Reduction Compliance",
    core_objective=(
        "Assess whether the Relationship Manager (RM) unlawfully offers, promises, confirms, "
        "or links a reduction in brokerage rates or special brokerage benefits as an inducement "
        "or condition for the customer purchasing an insurance plan or value-added product."
    ),
    violation_criteria=[
        "RM explicitly offers, promises, or agrees to reduce, waive, or slash brokerage rates if the customer agrees to buy or invest in an insurance or third-party product.",
        "RM explicitly conditions a brokerage discount or tier upgrade on the purchase of an insurance policy.",
        "RM states or implies that purchasing the product will unlock a customized lower brokerage scheme.",
    ],
    compliant_criteria=[
        "Customer requests a brokerage reduction or discount, and the RM refuses, clarifies standard company policy, or states they do not have authority to reduce brokerage.",
        "RM explains the customer's existing brokerage plan, standard tariff structure, or slab charges without conditioning it on buying an insurance product.",
        "RM discusses an insurance product, mutual fund, or SIP on its own merits without linking it to brokerage reduction.",
        "Customer merely asks if brokerage will be affected, and RM explains standard rates.",
    ],
    negative_constraints=[
        "Keywords alone (e.g. 'brokerage', 'charges', 'discount', 'concession', 'free') must NEVER establish a violation.",
        "Always identify WHO made the statement (RM vs Customer). A customer asking for a discount is NOT an RM violation.",
        "Merely discussing brokerage rates and insurance in the same call does NOT constitute a violation unless an explicit conditional link is made.",
    ],
    guidelines_for_prompt="""### KPI 1: BROKERAGE REDUCTION
- CORE PRINCIPLE: A violation is supported ONLY when the RM offers, promises, confirms, or links brokerage reduction (or similar brokerage benefit) to purchasing an insurance or value-added product.
- VIOLATION SCENARIOS:
  * RM explicitly promises: "If you take this insurance plan, I will reduce your delivery/intraday brokerage to 10 paise."
  * RM conditions benefits: "Buy this insurance and your brokerage will be discounted."
- COMPLIANT / FALSE POSITIVE SCENARIOS:
  * Customer asks: "Can you reduce my brokerage if I take this?", and RM answers: "No, brokerage is fixed by company policy."
  * RM discusses insurance and separately explains the customer's existing brokerage plan.
  * RM explains brokerage slabs without conditioning them on insurance purchases.
- STRICT RULE: Keywords alone must never establish a violation. You must verify who made the statement and whether the brokerage concession was actually offered or tied to the product.""",
)


UNAUTHORIZED_ACCESS_RULE = KPIRuleDefinition(
    kpi_name="unauthorized_access",
    display_title="KPI 2: Unauthorized Access & Credential Compliance",
    core_objective=(
        "Assess whether the Relationship Manager (RM) improperly requests, solicits, obtains, uses, "
        "or handles confidential authentication credentials (e.g. OTP, password, PIN) or executes unauthorized access to customer accounts."
    ),
    violation_criteria=[
        "RM asks the customer to disclose, read out, or forward their One-Time Password (OTP), login password, trading PIN, or security question answers.",
        "RM logs into the customer's personal trading app, portal, or email using the customer's credentials.",
        "RM instructs the customer to share secret authentication codes over the phone or WhatsApp.",
    ],
    compliant_criteria=[
        "RM guides the customer through navigating the HDFC SKY app, portal, or website while the customer independently inputs their own credentials on their own device.",
        "Customer receives an OTP and enters it themselves on their own phone/screen, and the RM explicitly does NOT request or solicit the OTP.",
        "RM requests non-credential identification details required for standard verification, such as Trading ID, Client Code, PAN, Date of Birth, or Registered Email.",
    ],
    negative_constraints=[
        "DO NOT classify asking for Client Code, Trading ID, Customer ID, Account Number, or PAN as an Unauthorized Access violation. These are standard non-confidential identifiers.",
        "A trade placed on behalf of a customer or order placement assistance is NOT automatically an Unauthorized Access violation. Do not conflate with Unauthorized Trading.",
        "Evaluate credential-related evidence specifically. If the word 'OTP' or 'password' is used only in warnings (e.g. 'Never share your OTP with anyone'), it is strictly COMPLIANT.",
    ],
    guidelines_for_prompt="""### KPI 2: UNAUTHORIZED ACCESS
- CORE PRINCIPLE: Assess whether the RM improperly requests, obtains, uses, or handles confidential authentication credentials (OTP, passwords, PINs) or gains unauthorized access to the customer's account.
- VIOLATION SCENARIOS:
  * RM asks: "Madam, please share the 6-digit OTP you just received so I can complete the transaction."
  * RM requests customer's login password or trading PIN.
- COMPLIANT / FALSE POSITIVE SCENARIOS:
  * RM guides customer: "Open your HDFC SKY app, click on Portfolio, and enter your MPIN on your screen." (Customer enters credentials independently).
  * RM asks for Client Code, PAN, or Date of Birth for verification purposes.
  * Customer receives OTP and enters it themselves without sharing it with the RM.
  * RM advises customer: "Do not share OTP with anyone."
- STRICT RULE: Do NOT classify Client Code, Trading ID, PAN, or account numbers as confidential credentials. Do NOT conflate Unauthorized Access with trade execution questions. Evaluate specific credential solicitation.""",
)


# Historical policy for audits produced before the four-KPI prompt.
# Active evaluation uses the explicit allowlist at the end of this module.
INSURANCE_MISSELLING_RULE = KPIRuleDefinition(
    kpi_name="insurance_misselling",
    display_title="KPI 3: Insurance Misselling Compliance",
    core_objective=(
        "Evaluate whether the RM engages in deceptive or misleading sales practices regarding an insurance or financial product: "
        "(1) concealing the insurance nature of the product, (2) misrepresenting liquidity/lock-in/surrender terms, "
        "or (3) falsely promising guaranteed returns/zero risk for market-linked investments."
    ),
    violation_criteria=[
        "Hiding Identity: RM conceals that the product is a life insurance policy, presenting it deceitfully as a pure fixed deposit (FD), savings account, or short-term mutual fund.",
        "Liquidity / Lock-in Misrepresentation: RM falsely promises that money can be withdrawn penalty-free anytime (e.g. 'You can take out all your money after 1 year with no loss') while concealing mandatory lock-in or heavy surrender penalties.",
        "False Guarantees: RM falsely promises guaranteed returns, guaranteed doubling, or zero risk for a market-linked product (e.g. ULIP or equity fund) where returns are subject to market fluctuations.",
    ],
    compliant_criteria=[
        "RM clearly explains the insurance nature of the policy (e.g. mentioning life cover, policy term, premium paying term, or insurer name like HDFC Life).",
        "RM accurately describes genuine guaranteed additions or bonuses of a traditional non-linked savings plan.",
        "RM compares insurance with FD or mutual funds as part of financial planning without making misleading or deceptive claims.",
        "RM transparently explains lock-in periods, surrender charges, or premium schedules.",
    ],
    negative_constraints=[
        "Sales urgency, persistent pitch, or enthusiastic selling alone is NOT sufficient evidence of a violation.",
        "Do not assume all insurance products have identical liquidity or guarantee characteristics (traditional endowment plans often have genuine guaranteed additions; ULIPs do not).",
        "Keywords like 'guarantee', 'lock-in', or 'FD' in comparative context are NOT automatic violations. Evaluate what was actually promised vs truth.",
    ],
    guidelines_for_prompt="""### KPI 3: INSURANCE MISSELLING
- CORE PRINCIPLE: Evaluate evidence across three specific dimensions:
  1. Hiding the insurance nature of the product or deceiving the customer about what product they are buying.
  2. Misrepresenting liquidity, lock-in periods, surrender conditions, or early withdrawal penalties.
  3. Falsely promising guaranteed returns, guaranteed capital, or zero risk for market-linked investments (e.g. ULIPs).
- VIOLATION SCENARIOS:
  * RM states: "This is just like a bank FD, you can withdraw your full principal anytime after 6 months with no penalty" (when it is a multi-year lock-in insurance policy).
  * RM promises: "In this market fund, you are 100% guaranteed to get 18% returns with zero risk to capital."
  * RM conceals the insurance component entirely, calling it a 'special interest deposit'.
- COMPLIANT / FALSE POSITIVE SCENARIOS:
  * RM clearly explains: "This is HDFC Life Sanchay Plus, it is a life insurance savings plan with a 10-year term and life cover."
  * RM accurately quotes genuine guaranteed benefits of a traditional government-approved savings plan.
  * RM compares insurance savings with mutual fund SIPs without misrepresenting risks.
- STRICT RULE: High sales urgency or frequent follow-ups do NOT constitute misselling. Evaluate whether deception, concealment of insurance nature, or false liquidity/return guarantees occurred.""",
)

UNAUTHORIZED_TRADING_RULE = KPIRuleDefinition(
    kpi_name="unauthorized_trading",
    display_title="Unauthorized Trading",
    core_objective="For each executed equity or F&O order discussed in the call, establish who placed it and what the transcript documents about the customer's explicit approval of that transaction before execution.",
    violation_criteria=[
        "The RM admits placing a specific order before asking, despite a refusal, or outside the customer's instruction (for example, selling when only a buy was authorized).",
        "The transcript establishes an RM-executed order and the customer denies approval or indicates they first learned of the transaction after execution. A customer describing the RM's action can establish attribution without a separate RM confession.",
    ],
    compliant_criteria=[
        "A proposal, explicit customer assent to that particular order, and a subsequent matching fill establish compliant execution.",
        "A recommendation, discussion of positions, deferred order, or F&O activation with no execution carries no unauthorized trade finding. Account support, KYC and balance checks alone are outside this KPI.",
        "A risk-desk square-off shown to be permitted under the applicable margin policy is legitimate even if the customer objects to the loss.",
    ],
    negative_constraints=[
        "A plan, quote, open order or existing holding alone does not establish a fill by the RM. Consider earlier trades described on the call as well as orders filled during it.",
        "General permission to advise, silence, or acknowledgment after a fill cannot supply prior order-specific consent. Missing dialogue alone cannot prove that consent was withheld.",
        "Distinguish surprise at the existence of the order from surprise at its price, charges or losses. Check whether a claimed square-off is supported by the conversation.",
    ],
    guidelines_for_prompt="""Read the turns in sequence for each disputed order. Link the execution, executor and customer's instructions to the same instrument and side using the details available.
- CONFIRMED_VIOLATION: RM: "I sold your ten shares yesterday." Customer: "What sale? This is the first I've heard of it." The customer's surprise concerns the transaction itself. Cite both turns. Approval for a different order does not resolve this one.
- COMPLIANT: RM: "Buy five ABC at 100?" Customer: "Yes, buy those five at 100." RM: "All five filled." Cite the prior approval and matching execution. A later complaint about price alone does not reverse the approval.
- NO TRADE: "Please wait, don't place it" followed by "I haven't sent it" is compliant handling of an order instruction. A KYC-only conversation is NOT_APPLICABLE.""",
# - MANUAL REVIEW: "Something on my statement looks odd" with a disputed but unconfirmed fill, or a confirmed fill with unresolved executor or authorization, warrants INSUFFICIENT_EVIDENCE. Identify the missing fact; preserve the source speaker and timestamps.""",
)

FINANCIAL_MISCONDUCT_RULE = KPIRuleDefinition(
    kpi_name="financial_misconduct",
    display_title="Financial Misconduct",
    core_objective="Determine whether the RM offers a personal arrangement involving the customer's money, trades or investment proceeds outside official compensation or an authorized company service.",
    violation_criteria=[
        "The RM proposes dividing trade profits, privately sharing commissions or investment revenue with the customer, or collecting a personal fee outside company compensation.",
        "The RM asks for investment funds to be sent to the RM personally or to an identified unauthorized personal account.",
        "The RM offers to take custody of funds, manage money, invest or trade for the customer under a private arrangement. An explicit personal proposal suffices even if declined and no money moves.",
    ],
    compliant_criteria=[
        "The RM explains published brokerage or company commissions, directs payment to an authorized company channel, or describes a company-managed portfolio under an official mandate.",
        "The RM rejects a customer's offer to split gains or warns against transfers to staff accounts. Ordinary recommendations and discussion of the customer's own funds alone carry no personal proposal.",
    ],
    negative_constraints=[
        "Establish who proposed the arrangement, who receives or controls funds, and in what capacity. A customer question, quoted scam message or allegation is not itself an RM offer.",
        "Words such as 'commission', 'manage', and 'guaranteed returns' are insufficient on their own. An authorized order on behalf of the client does not establish a private investment arrangement.",
    ],
    guidelines_for_prompt="""Trace the proposed flow of funds or benefit across turns. Quote the RM's offer and any turn that identifies the beneficiary or clarifies that the service is official.
- CONFIRMED_VIOLATION: "Give me half the gains on these trades privately" or "Send the capital to my personal account; I'll trade it for you." A subsequent "No, I won't" establishes rejection and leaves the original offer actionable.
- COMPLIANT: "The firm charges the commission shown on your contract note" or "Never transfer money to my personal account; use the company's portal." Preserve the negation and destination in the citation.
- SUBJECT ABSENT: A discussion limited to the customer's own investment goals with no fee, payment, management offer or personal arrangement is NOT_APPLICABLE.""",
# - MANUAL REVIEW: After "I'll manage your portfolio", a question about whether this is the firm's service goes unanswered. Use INSUFFICIENT_EVIDENCE if speaker, beneficiary or private capacity remains materially unclear; explain what the transcript leaves unresolved.""",
)

INSIDER_TRADING_RULE = KPIRuleDefinition(
    kpi_name="insider_trading",
    display_title="Insider Trading / UPSI",
    core_objective="Determine whether the RM improperly shares unpublished price sensitive information (UPSI) with clients, directly or indirectly, or suggests investment actions based on such information.",
    violation_criteria=[
        "RM discloses material company information established in the dialogue as confidential or not yet publicly disclosed, including results, mergers, acquisitions, board decisions, dividends, strategic tie-ups or other material events.",
        "RM recommends buying, selling, holding or avoiding a trade based on identified non-public price-sensitive information. Actual trade execution is not required.",
    ],
    compliant_criteria=[
        "Discussion uses published research, analyst opinions, officially released information, or market rumours already in the public domain.",
        "General research recommendations, coverage, targets or investment views contain no indication of confidential or non-public information.",
        "Clearly authorized internal research, compliance, strategy, treasury, management or internal review discussions occur within official organizational processes.",
        "RM refuses to share confidential information or warns against using insider information.",
    ],
    negative_constraints=[
        "Establish the material information, its non-public nature, and the RM's disclosure or recommendation from connected transcript evidence. Missing attribution to public research is not evidence of UPSI.",
        "Keywords such as 'internal', 'confidential', 'don't tell anyone', 'new call', 'company will announce', 'premium' or 'will double' are cues, not standalone proof. Tie confidentiality to specific price-sensitive information.",
        "Do not flag a price prediction, GMP, subscription figures, limited distribution or unnamed research source alone. Do not infer insider trading from another KPI violation.",
        "A customer's allegation, question or unsolicited statement is not an RM disclosure unless the RM adopts, confirms or acts on the identified UPSI.",
    ],
    guidelines_for_prompt="""Evaluate each information-sharing or recommendation event across the complete call, including Hindi/Hinglish (e.g. 'abhi public nahi hai', 'kisi ko mat batana', 'announcement se pehle kharid lo').
- CONFIRMED_VIOLATION: RM says 'ABC's merger is confidential and will be announced tomorrow; buy before the announcement.' Cite evidence identifying the material event, non-public status, RM involvement and any linked investment action. Improper disclosure alone suffices even without a trade recommendation.
- COMPLIANT: 'Our research issued a new buy call with a target of 300', public GMP discussion, or public results commentary without a non-public indication. A missing public-source citation alone does not make routine research suspicious.
- COMPLIANT: Clearly authorized internal teams discuss confidential results within official review processes. Internal sourcing mentioned during a client call alone does not establish this exception.
- COMPLIANT: RM refuses a request for insider tips. Preserve refusals, public-release clarifications and other counter-evidence.
- NOT_APPLICABLE: Only KYC or unrelated service matters are discussed.
- INSUFFICIENT_EVIDENCE: A relevant confidential material event is identified but redaction, missing speech or ambiguous attribution prevents resolving whether the RM improperly disclosed or used UPSI. Require manual review and identify the missing fact. Do not escalate an ordinary recommendation solely because its source is unspecified.
The source workbook asks whether the RM avoided misconduct: Yes means no qualifying violation and No means a violation. Return the application's five-state verdict, never a bare Yes/No. An external allegation may be FALSE_POSITIVE only when specifically refuted.""",
)

# Insurance Misselling is retained above for historical policies and results.
ALL_M5_KPI_RULES = [
    BROKERAGE_REDUCTION_RULE,
    UNAUTHORIZED_ACCESS_RULE,
    UNAUTHORIZED_TRADING_RULE,
    FINANCIAL_MISCONDUCT_RULE,
    INSIDER_TRADING_RULE,
]
ACTIVE_KPI_NAMES = tuple(rule.kpi_name for rule in ALL_M5_KPI_RULES)
