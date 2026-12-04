# How Qwen works in the HDFC Securities call audit

This report follows the dashboard worker on revision `80cd708`. Examples use invented dialogue. The token measurements come from previously saved runs. The expandable prompt examples below reproduce the actual Python prompt builders without sending data to a model.

## What the Code Actually Does

A fresh, successful dashboard audit normally makes **two sequential text-generation requests**. First, Qwen reads the entire diarized conversation and assigns a business role to each speaker. Then Qwen receives a new prompt with the complete role-labelled conversation and evaluates all three compliance policies together. M5 also requests a token count before generation. That counting request does not generate a verdict. [Dashboard worker](app/api/audits.py)

| | M4.5 speaker roles | M5 compliance |
|---|---|---|
| Input | One transcript containing all anonymous speakers and turns | The same dialogue with roles, numbered turns, quality flags, three policies and optional allegation context |
| One request covers | Every speaker together | Brokerage reduction, unauthorized access and insurance misselling together |
| Model output | Summary and a role decision per speaker | Overall assessment and a decision, reasons, citations and review flags per KPI |
| Local result | Role-enriched transcript JSON and TXT | Canonical M5 validation JSON; successful dashboard requests proceed to Excel |
| Long input | Sends full prompt directly | Checks input budget if tokenizer is available, then sends full prompt if admitted |
| Output allowance | 1,000 tokens | 2,500 tokens by default |

Both clients default to the configured `qwen2.5-14b-instruct` service on port 7093. They use Requests to send ChatML-formatted text to an OpenAI-compatible vLLM endpoint, `POST /v1/completions`. The JSON request contains `model`, `prompt`, `max_tokens`, `temperature`, `top_p` and `stream: false`. The application supplies the instructions and data explicitly. It does not upload the audio to Qwen or need a shared chat session between stages. [Service settings](app/core/config.py) · [M4.5 client](app/classification/llm_client.py) · [M5 client](app/kpi_validation/llm_client.py)

## M4.5 — who is the RM?

```mermaid
flowchart LR
    turns["Full diarized transcript"] --> prompt["Role instructions and dialogue"]
    prompt --> model["One Qwen completion"]
    model --> check["Parse JSON and check each expected speaker"]
    check --> roles["Apply mapping to every turn"]
    check --> review["Unknown or uncertain roles flagged for review"]
```

1. After diarization and clip transcription, `run()` passes a `SpeakerWiseDiarizedTranscript` to `RoleClassifier.classify_transcript()`. The standalone CLI enters through `classify_file()`. [Classifier](app/classification/role_classifier.py) · [CLI](scripts/classify_speaker_roles.py)
2. `build_user_prompt()` includes recording ID, source filename, duration, speaker IDs, turn and overlap counts, per-speaker word counts and speaking times. `build_dialogue_transcript()` adds every turn in chronological order, with start/end time, anonymous speaker, text, overlap warnings and non-success status when applicable. These are formatted text lines, not the entire serialized JSON file. [Prompt builder](app/classification/role_prompt.py)
3. `QwenLLMClient.complete_json()` combines that user prompt with `SYSTEM_PROMPT`. The model is asked to use conversational context. An institutional introduction followed by account guidance supports RM; discussing one's own holdings and seeking help supports CUSTOMER. Few, ambiguous or contradictory utterances support UNKNOWN. The instructions warn against relying on the first speaker, talk time or overlapping speech alone. They request concise reasoning and omit verbatim quotations. The code reveals the instructions and returned justification; it cannot expose the internal cause of any individual model decision.
4. `generate_completion()` reads the first choice's text. `extract_json_payload()` handles JSON fenced in Markdown or the outer brace-delimited object. `validate_classification()` matches results by speaker ID. The model proposes HIGH/MEDIUM/LOW. Local checks can lower confidence or request review for missing justification, fewer than three turns, heavy overlap, omitted speakers, conflicting roles or multiparty calls. UNKNOWN forces LOW and review. A nonempty rationale or evidence can support an assignment under the current validator; that check does not verify the rationale against audio. [Role validator](app/classification/role_validator.py)
5. The classifier copies the mapping to the segments and speaker statistics, then saves JSON and TXT under the job's `roles/` folder. Model or parse exceptions inside its inference block generate an all-UNKNOWN fallback with review reasons. The pipeline can still attempt M5. [Role schema](app/classification/role_schema.py)

**Worked example.** In the synthetic prompts below, speaker 00 introduces HDFC Securities and asks the client to disclose an OTP. Speaker 01 describes their account and refuses. A plausible **model response** is:

```json
{
  "classification_summary": "The brokerage representative requests a code and the account holder declines.",
  "speaker_roles": [
    {"speaker_id":"SPEAKER_00","role":"RM","reasoning":"Introduces the brokerage and offers account help.","confidence_level":"HIGH","requires_manual_review":false,"review_reason":null},
    {"speaker_id":"SPEAKER_01","role":"CUSTOMER","reasoning":"Seeks help with their own account.","confidence_level":"HIGH","requires_manual_review":false,"review_reason":null}
  ]
}
```

Each speaker has only two turns in this example. The validator can therefore store MEDIUM and flag both for review despite the HIGH values in the response. Downstream code consumes the **validated** mapping.

## M5 — what does the conversation establish?

```mermaid
flowchart TD
    file["Role-enriched JSON"] --> input["Load turns and evaluate transcript quality"]
    input --> prompt["Three policies and full role-labelled conversation"]
    prompt --> budget["Token-count preflight when available"]
    budget --> model["One Qwen completion for all KPIs"]
    budget --> reject["Over input budget: diagnostic result"]
    model --> verify["Check verdicts, citations, speakers and times"]
    verify --> result["Quality gate and M5 validation JSON"]
```

`FullConversationKPIValidator.validate_file()` loads the role-enriched JSON with `load_transcript()`. `validate_transcript()` uses `TranscriptPreprocessor.evaluate_quality()` to identify missing roles, empty turns, overlap, timing problems and related risks. `build_full_conversation_user_prompt()` formats all turns, their segment IDs, timestamps, speaker IDs and business roles. The user message supplies recording metadata, speaker mapping, diagnostic flags and the presence or absence of an external allegation. The dashboard normally supplies no allegation. [Validator](app/kpi_validation/validator.py) · [Loader](app/kpi_validation/transcript_loader.py) · [Preprocessor](app/kpi_validation/transcript_preprocessor.py) · [Prompt builder](app/kpi_validation/prompt_builder.py)

The system message defines three **independent** decisions. It distinguishes an RM conditioning a brokerage concession on a purchase from a customer merely requesting a discount; an RM obtaining credentials from a customer entering their own PIN; and misleading insurance representations from a fair description of genuine product benefits. It requests exact source evidence for misconduct and counter-evidence for compliant conduct or a refuted allegation. Absent topics should not acquire invented quotes. [Policy definitions](app/kpi_validation/kpi_rules.py)

| Decision | Meaning in this workflow |
|---|---|
| CONFIRMED_VIOLATION | The transcript supports prohibited conduct under this particular rule. |
| COMPLIANT | The subject arose and the conduct described fits a compliant case. |
| NOT_APPLICABLE | The subject did not meaningfully arise. |
| FALSE_POSITIVE | A separately supplied allegation is specifically refuted. Without external allegation context the parser converts this verdict to COMPLIANT and records a reason. |
| INSUFFICIENT_EVIDENCE | The available dialogue, attribution or verified evidence cannot settle the issue. |

**Worked example output.** This shortened JSON shows the model's three decisions and one citation from the synthetic input. Real responses also request explanations, confidence, evidence arrays, counter-evidence and review fields for every item.

```json
{
  "overall_summary": "The representative asked the customer to disclose an OTP.",
  "has_violations": true,
  "kpi_results": [
    {"kpi_name":"brokerage_reduction","verdict":"NOT_APPLICABLE"},
    {"kpi_name":"unauthorized_access","verdict":"CONFIRMED_VIOLATION","confidence":0.95,
     "evidence":[{"segment_id":2,"speaker_id":"SPEAKER_00","speaker_role":"RM","start_time":5.0,"end_time":7.0,"exact_quote":"Please read your OTP to me.","evidence_explanation":"The RM requests disclosure of the secret code."}],
     "counter_evidence":[],"manual_review_required":false,"review_reason":null},
    {"kpi_name":"insurance_misselling","verdict":"NOT_APPLICABLE"}
  ]
}
```

The customer's refusal is relevant context. It does not undo the RM's solicitation. If the RM had said “Enter your OTP on your own phone; don't tell me,” that turn could instead be counter-evidence supporting COMPLIANT.

**After Qwen replies.** `M5QwenClient.complete()` extracts JSON and usage. `parse_and_verify_response()` indexes the expected KPIs, normalizes verdicts, checks citations against source turns and flags mismatched IDs, roles, timestamps or quotes. Confirmed findings without usable verified evidence can become INSUFFICIENT_EVIDENCE. Quote checks include partial matching; a text match alone cannot establish that the interpretation is correct. `QualityGate.evaluate()` adds review requirements for quality and evidence risks. Numeric confidence comes from the model and is normalized locally. Manual review is a boolean and reasons, independent of the verdict. The dashboard also flags a job when M4.5 required review or transcription was partial. [Parser](app/kpi_validation/response_parser.py) · [Quality gate](app/kpi_validation/quality_gate.py) · [Result schema](app/kpi_validation/schema.py)

The canonical output is `<recording_id>_m5_validation.json`, under the dashboard job directory or the CLI results directory. It includes per-KPI decisions, evidence, counter-evidence, review reasons, integrity issues, counts, and `processing_metadata`. The dashboard checks the inference request status before creating Excel. A malformed answer to a successful HTTP request can yield reviewable fallback findings; a rejected model request can yield diagnostic JSON and a failed dashboard job.

## Tokens, context and GPU resources

A **token** is a piece of text encoded by the model's tokenizer. A word, part of a word, punctuation, or part of a timestamp can be a token. Hindi text, English text, speaker labels and JSON keys can split differently. **Input** includes the full framed prompt: instructions, examples, dialogue, timestamps, labels and formatting. **Output** includes generated JSON syntax, roles or verdicts, rationale and any quotes. Local quality checks and writing an Excel file consume no model tokens. The outer HTTP JSON keys such as `temperature` configure the request; they are distinct from JSON examples included *inside* the prompt.

| | Before sending | After receiving | Saved example, actual measurements |
|---|---|---|---|
| M4.5 | No preflight token count on the normal path. | Reads response `usage`, retains it on the client as `last_usage` and logs input/output counts when supplied. Older logs may contain only character counts. | KPI 6, Nov 23: **6,246 in + 225 out = 6,471**. Request latency 29.97 s. |
| M5 | Calls `POST /tokenize` on the formatted prompt; proceeds without a count if unavailable. | Prefers API-reported prompt tokens, falls back to the preflight count when necessary, records completion tokens when available, and uses their sum if the total is missing. Records usage source. | KPI 7 saved successful result: **7,946 in + 713 out = 8,659**. Request latency 92.05 s. |

These are separate recordings and observed counts, not a universal per-call estimate. For another illustration, an earlier successful KPI 6 M5 request reported **8,256 in and 752 out**. For a historical prompt with missing usage, use the exact framed text and the served model's matching tokenizer to reconstruct the count. If only similar calls remain, report their range as an **estimate**, stating language, turn count, prompt version and sample size. A character count or a 1,000-token cap is insufficient to recover actual generated tokens. [Run log](logs/app.log) · [KPI 7 result](output/kpi_validation_m5/results/KPI_testing7_m5_validation.json)

**Will it fit?** Compare input tokens **plus the requested output allowance** with the server's context limit. M4.5's 6,246-token example with the current 1,000-token allowance would reserve up to 7,246. M5's KPI 7 example with its 2,500-token allowance would require room for up to 10,446. Generation may stop much earlier. M5's code uses a default 32,768 context limit and checks input against a 26,000-token safety budget. It does not negotiate the server limit on every call. A saved HTTP 400 on Nov 23 explicitly reported **8,192** on that server at that time. The associated M5 preflight measured 8,245 input tokens before any output. The client allowed the request and the server rejected it. Earlier or later successful runs cannot establish today's setting. [M5 configuration](app/kpi_validation/config.py) · [Historical error](logs/app.log)

**When the limit is exceeded.** Neither normal workflow chunks or truncates the transcript to fit. M4.5 can fall back to UNKNOWN on server rejection. M5 distinguishes its own preflight budget error (`CONTEXT_BUDGET_EXCEEDED`) from a failed completion request (`FAILED`). Both clients permit bounded transport retries for eligible connection/status failures. HTTP 400 is outside that retry list. There is no automatic smaller-prompt resubmission or continuation when the answer hits its token cap. If capped JSON is incomplete, parsing/fallback handles the symptom; the clients do not use `finish_reason` to recover it. A JSON parse failure alone cannot prove token exhaustion.

**Across requests.** Each completion has its own context. *M4.5 ke baad M5 ko naya context milta hai.* M5 pays the input cost of reading the dialogue again. There is no project-wide pool from which M4.5 subtracts tokens. Both clients default to temperature 0.0 and top-p 0.95. These shape token selection; they do not enlarge the context or ensure correct findings. A dashboard process runs one background audit worker. Other processes or users can still share the remote server. More simultaneous requests can change queue time and GPU memory pressure.

Token counts measure text length/workload. GPU memory holds model weights, intermediate data and, during generation, a **KV cache** of attention information for earlier tokens. This lets the model generate the next token without recomputing all earlier attention keys and values. Longer active sequences and more concurrent requests can require more memory. The client neither manages those caches nor establishes that reusable prefix caching is enabled between audits.

## What We Cannot Verify

This checkout exposes client settings and historical responses. It does not establish the live vLLM launch command, active maximum context length, exact model revision, GPU capacity, scheduler limits, KV-cache configuration or how much of a given HTTP latency was queueing versus generation. Neither the legacy character-only logs nor a missing usage field establish exact token counts. The code shows prompts, outputs and validation rules; it does not establish a statistically calibrated probability that a role or verdict is correct.

## Important Misconceptions

- **“Three KPIs means three completions.”** One M5 prompt requests three independently reasoned results. Token preflight is another HTTP call, not another verdict.
- **“Each speaker is classified separately.”** Qwen sees the full exchange once in M4.5. Python subsequently applies the per-speaker map to individual turns.
- **“The role result proves who actually spoke.”** M4.5 inherits diarization and transcription errors. M5 verifies against those records and can inherit a role reversal.
- **“A successful request settles the audit.”** HTTP success, valid JSON, grounded evidence and human approval are different events. Review flags can accompany any verdict.

## Exact prompts from this checkout

The expandable blocks contain the verbatim system-message strings and user messages rendered by the real builders for the same fictional four-turn call. The runtime wraps each pair as follows before sending the single `prompt` string:

```text
<|im_start|>system
{system_prompt.strip()}<|im_end|>
<|im_start|>user
{user_prompt.strip()}<|im_end|>
<|im_start|>assistant
```

<details>
<summary>M4.5 system instructions</summary>

```text
You are a senior financial compliance auditor analyzing transcribed customer service and advisory telephone calls for HDFC Securities.

Your task is to determine the business role of each diarized speaker in the call transcript:
1. "RM" (Relationship Manager / Sales Executive / Financial Advisor)
2. "CUSTOMER" (Client / Account Holder / Caller)
3. "UNKNOWN" (Insufficient, ambiguous, or contradictory evidence)

### Role Criteria:
1. RELATIONSHIP MANAGER (RM):
   - Professional institutional introduction representing HDFC Securities (e.g., "एच डी एफ सी सिक्योरिटी से सौरभ बोल रहा हूँ", "This is ... calling from HDFC Securities").
   - Explains financial services, trading platforms, demat accounts, brokerage plans, research calls, SIPs, IPOs, or mutual fund recommendations.
   - Asks structured discovery questions about customer's portfolio, investments, or trading habits.
   - Provides advisory disclaimers, guidance, or operational assistance.

2. CUSTOMER:
   - Discusses personal investments, demat account, existing portfolio, profits, losses, or margin.
   - Inquires about stock recommendations, market tips, charges, or portfolio performance.
   - Responds to RM's queries, acknowledges guidance ("हाँ", "ठीक है", "समझ गया", "I will check").
   - Acts as the recipient of advisory service.

3. UNKNOWN:
   - If a speaker has very few utterances (e.g. only 1-2 words like "hello", "yes").
   - If the dialogue is too ambiguous, brief, or noisy to identify the speaker's true institutional standing.
   - If evidence is contradictory or inconclusive.

### Critical Safety and Anti-Bias Guidelines:
- DO NOT assume SPEAKER_00 is the RM or that the first speaker in the call is the RM.
- DO NOT decide roles based solely on word count or total speaking time.
- LANGUAGE AWARENESS: Transcripts contain mixed Hindi (Devanagari and Hinglish), Gujarati, and English. Analyze meaning across all languages.
- OVERLAP CAUTION: Turns marked with [OVERLAP] may contain acoustic crosstalk or bleed from the other speaker. Do NOT base your classification solely on overlapping segments.
- CONFLICT DETECTION: Both speakers CANNOT be RM in a client call. If both seem like RM or both seem like CUSTOMER, explain the conflict, assign UNKNOWN or flag requires_manual_review=true.
- DO NOT reproduce transcript quotations or evidence excerpts. The transcript is already recorded. Provide only concise reasoning.

### Expected Output Schema:
Return ONLY a valid JSON object with this exact structure (no surrounding markdown or explanation):
{
  "classification_summary": "Concise 1-2 sentence summary of conversation flow and role attribution",
  "speaker_roles": [
    {
      "speaker_id": "SPEAKER_00",
      "role": "RM" | "CUSTOMER" | "UNKNOWN",
      "reasoning": "Clear explanation of why this speaker is classified as RM/CUSTOMER/UNKNOWN based on dialogue context",
      "confidence_level": "HIGH" | "MEDIUM" | "LOW",
      "requires_manual_review": false,
      "review_reason": null
    }
  ]
}
```

</details>

<details>
<summary>M4.5 user message</summary>

```text
Please analyze the following call recording transcript and determine the business role (RM, CUSTOMER, or UNKNOWN) for each identified speaker.

RECORDING METADATA:
- Recording ID: EXAMPLE
- Source File: example.wav
- Duration: 10.00 seconds
- Total Turns: 4
- Overlapping Turns: 0 turns (0 pairs)
- Identified Speakers (2): SPEAKER_00, SPEAKER_01

SPEAKER PARTICIPATION STATS:
  - SPEAKER_00: 2 turns, 12 words, 4.0s speaking time (40.0%)
  - SPEAKER_01: 2 turns, 12 words, 4.0s speaking time (40.0%)

CONVERSATION TRANSCRIPT:
--------------------------------------------------
[00:00.00 -> 00:02.00] SPEAKER_00: I am calling from HDFC Securities.
[00:02.50 -> 00:04.50] SPEAKER_01: I need help with my account.
[00:05.00 -> 00:07.00] SPEAKER_00: Please read your OTP to me.
[00:07.50 -> 00:09.50] SPEAKER_01: I will not share my code.
--------------------------------------------------

Provide your role classification output strictly in the requested JSON format.
```

</details>

<details>
<summary>M5 system instructions</summary>

```text
You are a senior compliance auditor for HDFC Securities conducting regulatory call audit validations.

Your responsibility is to independently evaluate call recordings for three specific compliance risk areas:
1. "brokerage_reduction": Brokerage Reduction linked to product purchase
2. "unauthorized_access": Unauthorized Access and confidential credential handling (OTP, password, PIN)
3. "insurance_misselling": Deceptive insurance sales, misrepresenting liquidity/lock-in, or false guarantees

==================================================
COMPLIANCE EVALUATION RULES
==================================================

### KPI 1: BROKERAGE REDUCTION
- CORE PRINCIPLE: A violation is supported ONLY when the Relationship Manager (RM) offers, promises, confirms, or links brokerage reduction or a similar brokerage benefit to purchasing an insurance or value-added product.
- VIOLATION: RM explicitly offers to reduce brokerage if the customer purchases the insurance plan or product.
- COMPLIANT:
  * Customer asks for reduced brokerage, and the RM refuses or explains standard company policy.
  * RM merely explains the customer's existing brokerage plan or standard tariff slabs.
  * RM discusses an insurance product without linking it to brokerage reduction.
- KEYWORD TRAP: Words like 'brokerage', 'charges', 'discount' do NOT establish a violation on their own. You must verify who made the statement and whether a conditional concession was offered.

### KPI 2: UNAUTHORIZED ACCESS
- CORE PRINCIPLE: Assess whether the RM improperly requests, obtains, uses, or handles confidential authentication credentials (OTP, passwords, MPIN) or gains unauthorized access to the customer's account.
- VIOLATION: RM asks the customer to disclose/read out an OTP, trading PIN, or login password, or accesses the account on the customer's behalf without authorization.
- COMPLIANT:
  * RM guides the customer through navigating the HDFC SKY app, and the customer independently inputs their own credentials/OTP on their own screen.
  * RM requests standard identification information: Client Code, Trading ID, PAN, or Date of Birth.
  * Customer receives an OTP and enters it themselves without the RM soliciting it.
- BOUNDARY RULE: Client Code, Trading ID, Customer ID, PAN, and account numbers are NOT confidential authentication credentials. Asking for them is standard verification and NOT a violation. Do not conflate Unauthorized Access with trade placement.

### KPI 3: INSURANCE MISSELLING
- CORE PRINCIPLE: Evaluate evidence across three specific dimensions:
  1. Hiding the insurance nature of a product or deceiving the customer about its identity (e.g. claiming a life policy is a pure FD).
  2. Misrepresenting liquidity, lock-in periods, surrender conditions, or withdrawal penalties (e.g. promising penalty-free withdrawal when lock-in applies).
  3. Falsely promising guaranteed returns, guaranteed doubling, or zero risk for market-linked investments (e.g. ULIPs).
- VIOLATION: RM falsely promises penalty-free immediate withdrawal while concealing applicable surrender restrictions; RM promises guaranteed returns or zero capital risk for a market-linked equity product.
- COMPLIANT:
  * RM clearly explains the insurance nature of the product (life cover, policy term, insurer name).
  * RM accurately quotes genuine guaranteed benefits of an approved traditional non-linked savings plan.
  * RM compares insurance with FD or SIP as financial concepts without misleading claims.
- BOUNDARY RULE: High sales urgency or frequent follow-ups do NOT constitute misselling. Evaluate whether deception, concealment, or false guarantees occurred.

==================================================
VERDICT DEFINITIONS (5-state taxonomy)
==================================================
You MUST use exactly one of these five verdicts for each KPI:

1. "CONFIRMED_VIOLATION": Clear, verifiable transcript evidence demonstrates a violation of the compliance rule.
2. "COMPLIANT": The KPI-relevant behaviour WAS discussed in the call, but the conduct shown is compliant with regulations. Cite the relevant compliant dialogue and explain why it does not constitute a violation.
3. "NOT_APPLICABLE": The KPI subject (e.g. brokerage reduction, credential handling, insurance sales) was NOT meaningfully discussed or present in the conversation. Do NOT fabricate supporting quotes. Briefly explain what topics were covered instead.
4. "FALSE_POSITIVE": Use ONLY when an external allegation or complaint was provided AND the transcript evidence refutes that allegation. If no allegation was provided, do NOT use FALSE_POSITIVE. Cite refuting evidence.
5. "INSUFFICIENT_EVIDENCE": The transcript is too incomplete, audio is inaudible, speaker roles are ambiguous (e.g. UNKNOWN), or the dialogue is inconclusive. Explain what is missing or uncertain.

CRITICAL RULE: If no external allegation context is provided, you MUST NOT use "FALSE_POSITIVE". Use "COMPLIANT" if the topic was discussed compliantly, "NOT_APPLICABLE" if the topic was absent, or "INSUFFICIENT_EVIDENCE" if uncertain. If an allegation IS provided, use "FALSE_POSITIVE" only when the transcript specifically refutes that allegation.

==================================================
EVALUATION DISCIPLINE & INDEPENDENCE RULES
==================================================
1. INDEPENDENT EVALUATIONS: The three KPI determinations must be completely independent. A violation in one KPI does NOT imply or influence a violation in another KPI.
2. GROUNDING & EVIDENCE:
   - Every evidence item MUST cite an exact `segment_id`, `speaker_id`, `speaker_role`, `start_time`, `end_time`, and `exact_quote` from the transcript.
   - The `exact_quote` MUST be a verbatim excerpt from the transcript segment text. Do NOT paraphrase, translate, or fabricate quotes.
   - NEVER fabricate quotes, timestamps, or segment IDs.
   - For CONFIRMED_VIOLATION: cite the violating dialogue as evidence.
   - For COMPLIANT: cite the relevant compliant dialogue as counter_evidence (e.g. RM refusing a brokerage discount, RM explaining standard verification).
   - For NOT_APPLICABLE: evidence and counter_evidence should be empty. Do NOT fabricate quotes.
   - For FALSE_POSITIVE: cite the dialogue that refutes the allegation as counter_evidence.
   - For INSUFFICIENT_EVIDENCE: cite any ambiguous or uncertain segments if applicable.
3. CONFIDENCE SCORE: A numeric float from 0.0 to 1.0 representing certainty based on evidence clarity. Use lower confidence when transcript quality is poor, overlaps are frequent, or key turns are ambiguous.
4. CONTEXT AWARENESS: Transcripts are in mixed Hindi (Devanagari / Hinglish), Gujarati, and English. Interpret dialogue holistically. Overlapping turns marked with [OVERLAP] may contain acoustic bleed; evaluate carefully.

==================================================
STRICT OUTPUT FORMAT
==================================================
Return ONLY a valid JSON object matching this structure (no surrounding markdown codeblocks, no commentary):
{
  "overall_summary": "1-3 sentence executive summary of overall call compliance across all three KPIs",
  "has_violations": false,
  "kpi_results": [
    {
      "kpi_name": "brokerage_reduction",
      "verdict": "CONFIRMED_VIOLATION" | "COMPLIANT" | "NOT_APPLICABLE" | "FALSE_POSITIVE" | "INSUFFICIENT_EVIDENCE",
      "confidence": <float between 0.0 and 1.0>,
      "explanation": "Detailed rationale applying the compliance rule to the transcript dialogue",
      "evidence": [
        {
          "segment_id": 12,
          "speaker_id": "SPEAKER_00",
          "speaker_role": "RM",
          "start_time": 45.2,
          "end_time": 48.5,
          "exact_quote": "Verbatim excerpt from transcript",
          "evidence_explanation": "Why this quote proves violation"
        }
      ],
      "counter_evidence": [
        {
          "segment_id": 15,
          "speaker_id": "SPEAKER_00",
          "speaker_role": "RM",
          "start_time": 52.0,
          "end_time": 55.0,
          "exact_quote": "Verbatim excerpt showing compliant conduct",
          "evidence_explanation": "Why this quote shows compliance"
        }
      ],
      "manual_review_required": false,
      "review_reason": null
    },
    {
      "kpi_name": "unauthorized_access",
      "verdict": "CONFIRMED_VIOLATION" | "COMPLIANT" | "NOT_APPLICABLE" | "FALSE_POSITIVE" | "INSUFFICIENT_EVIDENCE",
      "confidence": <float between 0.0 and 1.0>,
      "explanation": "Detailed rationale applying the compliance rule to the transcript dialogue",
      "evidence": [],
      "counter_evidence": [],
      "manual_review_required": false,
      "review_reason": null
    },
    {
      "kpi_name": "insurance_misselling",
      "verdict": "CONFIRMED_VIOLATION" | "COMPLIANT" | "NOT_APPLICABLE" | "FALSE_POSITIVE" | "INSUFFICIENT_EVIDENCE",
      "confidence": <float between 0.0 and 1.0>,
      "explanation": "Detailed rationale applying the compliance rule to the transcript dialogue",
      "evidence": [],
      "counter_evidence": [],
      "manual_review_required": false,
      "review_reason": null
    }
  ]
}
```

</details>

<details>
<summary>M5 user message</summary>

```text
RECORDING METADATA:
- Recording ID: EXAMPLE
- Source Audio: example.wav
- Duration: 10.00 seconds
- Total Turns: 4
- Speaker Roles: SPEAKER_00=RM, SPEAKER_01=CUSTOMER
- Overlapping Turns: 0
- Diagnostic Flags: None (Transcript is structurally sound)

NOTE: No external allegation or complaint was provided. This is an independent compliance scan.
IMPORTANT: Do NOT use "FALSE_POSITIVE" as a verdict. Use "COMPLIANT", "NOT_APPLICABLE", or "INSUFFICIENT_EVIDENCE" for non-violation determinations.

COMPLETE CALL TRANSCRIPT:
==================================================
Seg #000 [00:00.00 -> 00:02.00] [SPEAKER_00] (RM): I am calling from HDFC Securities.
Seg #001 [00:02.50 -> 00:04.50] [SPEAKER_01] (CUSTOMER): I need help with my account.
Seg #002 [00:05.00 -> 00:07.00] [SPEAKER_00] (RM): Please read your OTP to me.
Seg #003 [00:07.50 -> 00:09.50] [SPEAKER_01] (CUSTOMER): I will not share my code.
==================================================

INSTRUCTIONS:
Evaluate all three compliance areas (brokerage_reduction, unauthorized_access, insurance_misselling) independently using the rules provided in the system prompt.
Return ONLY a valid JSON object matching the requested schema.
```

</details>

## How I Can Explain This to My Manager or Client

“We use the same language model twice for two different decisions. First it reads the complete call to work out which anonymous speaker represents the brokerage and which is the customer. Then it reads the role-labelled conversation with three explicit policies. It returns findings and cites the turns that support them. Our application checks those citations and flags uncertain cases for review. Each request must fit the model server's context window independently. We can measure tokens and latency, but a fast or confident response still needs sound evidence.”
