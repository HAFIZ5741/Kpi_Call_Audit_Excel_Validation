# HDFC Securities Call Audit Automation — technical walkthrough

**Scope.** This describes the dashboard upload path on branch `call_audit_ui` at revision `3546e89`. Source code establishes the current behavior. Saved audit files and logs illustrate particular historical runs. Model cards describe the published models; they do not establish the exact weights, hardware or runtime flags on your servers. Numerical teaching examples below are explicitly hypothetical. This inspection did not execute an audit.

## 1. Project overview

The application takes a call recording and answers three different questions. **Who spoke when?** Pyannote estimates intervals and assigns anonymous speaker labels. **What did they say?** Bodhan transcribes one audio excerpt per interval. **What does it mean for the audit?** Qwen first infers business roles across the conversation, then evaluates three compliance policies. The result is a per-KPI decision with reasons, supporting or contrary evidence, uncertainty and review flags.

The defining implementation choice is the order of those questions. The app already knows which interval it is processing when it asks for text. Its timestamp is a way to find the relevant part of the call. It cannot tell you the instant at which an individual word was spoken.

For a developer, the best entry point is the five numbered stages in [the audit worker](app/api/audits.py). For a reviewer, start with the M5 JSON, follow a cited segment ID into the role-enriched transcript, and listen to the corresponding audio interval, including nearby speech if the boundary is unclear.

## 2. Project structure

| Location | Responsibility and evidence of use |
|---|---|
| [frontend/src/App.jsx](frontend/src/App.jsx), [app/main.py](app/main.py), [run.py](run.py) | React upload, status polling, detail and download views; FastAPI lifecycle, routes, CORS and optional mounted frontend build at `/workspace`; server entry point. The UI sends a binary body to `POST /api/audits?filename=…`. |
| [app/api/audits.py](app/api/audits.py) | `upload`, `run`, `save`, `list_jobs`, `download`, `mark_interrupted`. File-backed job state and a one-worker thread pool. This module's imports inside `run` identify the active pipeline. |
| [app/core](app/core) | Settings, environment overrides, service URLs, directories, console and rotating-file logging. [config.py](app/core/config.py) contains defaults. [.env.example](.env.example) documents settings. Deployment-specific secrets are unnecessary to explain the architecture. |
| [app/audio](app/audio) and `bin/` | FFmpeg discovery and conversion. Metadata inspection, quality analysis and batch processing also exist. The dashboard calls `preprocess_audio` directly. |
| [app/diarization](app/diarization) | Active remote Pyannote client, speaker-wise clip transcription and schemas. Also contains alternative local/remote diarizers, a timestamped-transcript aligner, role mapping/enrichment and QA tools. |
| [app/transcription](app/transcription) | Standalone full-file transcription clients, Whisper support and generic transcript schema. The dashboard uses the Bodhan HTTP method in `speaker_wise_transcriber.py`; it does not run the full-file transcription CLI as a preliminary step. |
| [app/classification](app/classification) | Active M4.5 client, prompt, classifier, local role validator and role-enriched schema. Evaluators compare predictions with reference labels separately. The similarly named `app/diarization/role_classifier.py` belongs to another path. |
| [app/kpi_validation](app/kpi_validation) | Active M5 loader, quality preprocessor, three policy definitions, full-conversation prompt, model client, output parser, quality gate, schemas and orchestration. |
| [app/reporting/excel_reporter.py](app/reporting/excel_reporter.py) | Builds the audit workbook from validation results. Dashboard uses this implementation rather than the similarly named `app/reports/` package. |
| [config](config), [app/benchmark](app/benchmark) | Financial key terms, a KPI-conditions JSON, STT provider comparisons, repetition and WER/CER evaluation. The M5 production prompt is written in Python. Editing the standalone conditions JSON alone would not rewrite it. |
| [scripts](scripts) | Separate entry points, not a shell script sequence run by the dashboard. `process_audio.py`, `speaker_wise_transcribe.py`, `classify_speaker_roles.py`, `validate_kpis_m5.py` and `generate_violation_report.py` expose related stages. `transcribe_audio.py`, `diarize_audio.py`, `diarize_speaker.py`, `manage_speaker_roles.py` and `enrich_transcripts.py` support alternate workflows. `benchmark_stt.py`, `validate_primary_transcripts.py`, `validate_diarization.py` and `evaluate_role_classification.py` support evaluation or diagnostics. |
| [tests](tests) | Stage-specific pytest suites for audio, STT clients, speaker-wise transcription, alternative alignment, role classification/evaluation, M5 and Excel, plus CLI/health checks. A passing unit test checks a software contract; it does not establish accuracy on real calls. |
| `input/`, `output/`, `logs/` | Source recordings and example spreadsheets, generated artifacts, and runtime logs. Dashboard jobs get UUID directories under `output/dashboard/`. Other CLIs use their configured default directories. |
| `app/email_service/`, `summarization/`, `validation/` under `app/` | Package names alone do not implement production stages. The dashboard worker has no email-delivery, PDF-generation or separate summarization call. |

**CLI orientation.** Example standalone invocations are `python scripts/speaker_wise_transcribe.py --input <processed.wav>`, `python scripts/classify_speaker_roles.py --input <speaker-wise.json>` and `python scripts/validate_kpis_m5.py --input <role-enriched.json>`. These are usage examples. Paths, reuse and overwrite options matter when reproducing a job. The dashboard passes explicit per-job destinations.

## 3. End-to-end architecture

| Order | Caller → implementation | Input → output | Why the next stage needs it |
|---|---|---|---|
| Intake | React → FastAPI `upload` | Named byte stream → `source.<suffix>`, UUID, queued `job.json`, HTTP 202 | Decouples a long audit from the browser request. Selecting a file and pressing **Start audit** are distinct actions. |
| 0 | `run` → [preprocess_audio](app/audio/preprocess.py) | Source → `audio/<id>.wav` | Gives the audio services one clock, channel layout and sample format. |
| 1a | [SpeakerWiseTranscriber.process_recording](app/diarization/speaker_wise_transcriber.py) → [PyannoteAPIClient.diarize_file](app/diarization/pyannote_api_client.py) | Full WAV → ordered `SpeakerTurn` objects and a separate diarization artifact | Provides speaker labels and intervals for slicing. |
| 1b | Same orchestrator → `_detect_overlaps`, `_transcribe_clip_bytes`, `_compute_speaker_stats` | One padded clip per turn → `transcript/<id>.json` and TXT | Produces chronological speaker-labelled text, true turn bounds, clip bounds, statuses and quality context. |
| 2 | `run` → [RoleClassifier.classify_transcript](app/classification/role_classifier.py) | Speaker-wise transcript → `roles/<id>.json` and TXT | Gives M5 a business role for each utterance and preserves its source interval. |
| 3 | `run` → [FullConversationKPIValidator.validate_file / validate_transcript](app/kpi_validation/validator.py) | Role-enriched JSON → `<id>_m5_validation.json` | Produces structured independent decisions, evidence and diagnostics. |
| 4 | `run` → [ExcelViolationReporter.generate_report](app/reporting/excel_reporter.py) | M5 result → `report.xlsx`, final job status and UI results | Makes the outcome downloadable. A successful audit can still need review. |

The browser periodically reads `GET /api/audits`; the worker updates the job file via temporary-file replacement. Report delivery uses `GET /api/audits/{job_id}/report`. The current worker prints stage timings and a final elapsed-time breakdown. The speech module also measures diarization and STT separately. Wall time includes remote-service waits.

## 4. Audio processing

**In ordinary language:** keep the original and make one consistently formatted listening copy. The dashboard accepts WAV, MP3, MPEG, M4A, FLAC and OGG filenames, checks nonempty input and a 100 MiB byte limit (shown as 100 MB in the UI). A supported suffix permits upload; FFmpeg must still be able to decode the bytes.

**Actual example.** Read-only FFprobe inspection of `input/recordings/KPI_testing6.mpeg` reports an MP3 stream, one channel, 48,000 Hz and 254.424 seconds. Its extension alone does not tell you these properties. FFprobe's compressed-stream bit-depth field is zero here; that is not zero-bit audio. Other uploads can have different layouts and rates.

[preprocess_audio](app/audio/preprocess.py) resolves the file, creates the destination, prevents writing over the source, locates FFmpeg with [ffmpeg_utils.py](app/audio/ffmpeg_utils.py), and runs a subprocess with `-i <source> -vn -acodec pcm_s16le -ac 1 -ar 16000 <destination.wav>`. It checks the process outcome and existence/nonzero size of the output. FFmpeg decodes, omits video, mixes to one channel if needed, resamples, and writes signed 16-bit little-endian PCM in WAV. FFmpeg failure or timeout raises a preprocessing error. The uploaded source is retained alongside the derivative.

A sample is one amplitude measurement. At 16 kHz, one second contains 16,000 mono samples. Sixteen-bit PCM describes the resolution of each sample. One second occupies about 32,000 bytes before headers. Downmixing and resampling produce predictable input for speech models. They can discard channel separation and high-frequency detail. Correct resampling changes the number of samples while keeping the elapsed time. Relabelling 48 kHz data as 16 kHz without resampling would make playback three times as long and invalidate all subsequent timing.

There is no explicit loudness normalization, denoising, silence trimming, time stretching or fixed-length chunking in this FFmpeg command. Loudness normalization could help inconsistent volume in another design, but it would not recover clipped speech or separate overlapping voices. This implementation preserves pauses on the source clock. Turn-dependent slicing happens later. `validate_audio` checks WAV, 16 kHz, one channel and positive duration with SoundFile. Preprocessing explicitly produces PCM16; the validator checks format/rate/channels and later reads samples as `int16`.

## 5. STT architecture

Speech-to-text produces written words from audio. In this dashboard its unit of work is **one diarization turn with boundary padding**. The full recording goes to the diarizer first. Then, for each sorted turn, Python reads the selected samples, writes a mono WAV to `io.BytesIO` using SoundFile, and sends those bytes in a multipart form to the Bodhan service.

[SpeakerWiseTranscriber._transcribe_clip_bytes](app/diarization/speaker_wise_transcriber.py) sends `file`, `lang`, `batch_size=1`, and `response_format=json` to `POST /transcribe` (default service port 7091). The clips are requested sequentially. A job with 69 turns therefore makes 69 logical STT requests on a fresh run, before any eligible transport retries. The model is hosted behind the configured endpoint; the dashboard does not download or initialize ASR weights.

The client consumes the stripped top-level `text`. Success produces `SUCCESS`; blank text produces `EMPTY`; handled network, timeout, HTTP and malformed-JSON errors produce `FAILED` with diagnostic details. The active path does not read STT word boundaries, sentence boundaries, speaker IDs or token probabilities. It emits `words: null`. Clip responses are incorporated into the speaker-wise JSON; individual raw HTTP bodies are not a required saved artifact.

## 6. Bodhan AI STT detailed explanation

The project records `bodhan-ai/indic-transcribe-flex:nemo` as the STT model identifier. In simple language the model listens to acoustic patterns and predicts a sequence of written pieces that make sense together. It can choose an incorrect name, number, negation or financial term even when its output reads fluently.

The publisher describes Indic-Transcribe-Flex as a Canary-family encoder–decoder model. A FastConformer encoder produces representations of the sound; a Transformer decoder generates text tokens conditioned on them. Subword tokenization lets the model generate partial words as well as complete ones. Task/language tokens help select output behavior. This is the published model architecture. The application implements an HTTP integration; the precise served revision, decoder settings, beam size, hardware, model-load lifecycle and any server-internal chunking are outside this checkout. [Bodhan model card](https://huggingface.co/bodhan-ai/indic-transcribe-flex) · [Publisher's architecture explanation](https://ai4bharat.iitm.ac.in/static-blogs/bodhan-asr/bodhan-asr.html)

The publisher lists Hindi and Gujarati and describes native-script, Romanized and code-mixed capabilities. That supports the plausibility of Hindi–English code-mixed transcription. It does not establish accuracy on this client's Hinglish calls. The application defaults to `hi` and offers a language override; the clip request has no explicit script-mode selection or per-turn language detector. A downstream prompt mentioning Gujarati is independent of how the ASR server interpreted a particular request. [Configuration](app/core/config.py) · [Published model capabilities](https://huggingface.co/bodhan-ai/indic-transcribe-flex)

## 7. Diarization architecture

**Diarization** estimates which anonymous speaker is active over which time interval. **Recognition** transcribes the words. **Identification** matches a voice to an enrolled person. **Verification** tests a claimed identity. **Business-role classification** interprets conversation content to decide RM, customer or unknown. The dashboard performs diarization, recognition and business-role classification. There is no enrolled-person identity check in this path.

The active client posts the complete standardized WAV to the configured Pyannote service at `/diarize` (default port 7092), with an optional speaker-count hint. The job records `pyannote/speaker-diarization-community-1`. The published pipeline performs speaker segmentation and grouping. Its model family and Community-1 release are identifiable; a deployed commit hash, speech-detection thresholds, exclusive-output selection and GPU configuration cannot be recovered from this client. There is no separate local VAD pass in the dashboard. [Client implementation](app/diarization/pyannote_api_client.py) · [Pyannote model card](https://huggingface.co/pyannote/speaker-diarization-community-1)

The client reads `segments`, normalizes the service's `speaker` labels, converts seconds to floats, rounds to three decimals, retains intervals with end ≥ start, and sorts by start and end. A missing speaker field defaults to `SPEAKER_00`; that can hide incomplete service metadata. Rounding precision does not certify boundary accuracy. Labels are local to this call. The same label on a second recording can refer to an entirely different person or role.

**Actual first two turns from the saved KPI 6 diarization** (no dialogue reproduced):

| Segment | Anonymous speaker | Start (s) | End (s) | Duration (s) |
|---|---|---:|---:|---:|
| 0 | SPEAKER_00 | 1.972 | 7.186 | 5.214 |
| 1 | SPEAKER_01 | 7.844 | 11.219 | 3.375 |

Source: `output/diarized_transcripts/speaker_diarization/da22e187-f3d4-4cef-9b2d-871d0c1b94e8.json`. The pure diarization JSON and companion TXT are separate from the job's combined transcript. Their writer records the provider, model, endpoint, duration, speaker counts and timing.

## 8. STT and diarization integration

The join key is **the current loop iteration**. Given turn `i`, its speaker and its time interval, the program extracts clip `i` and calls Bodhan. The returned text is stored directly in segment `i`. There is no global text string waiting to be split, and no comparison between the meaning of a sentence and the sound of a speaker. [Actual loop and schema](app/diarization/speaker_wise_transcriber.py) · [SpeakerWiseSegment](app/diarization/speaker_wise_schema.py)

For duration `D`, sample rate `f`, padding `p` seconds, and diarized bounds `s,e`:

```text
clip_start = max(0, s - p)          first = round(clip_start * f)
clip_end   = min(D, e + p)          stop  = round(clip_end   * f)
audio sent = samples[first:stop]    text  = Bodhan(audio sent, language)
stored row = (segment_id, speaker_id, s, e, clip_start, clip_end, text)
```

Here `stop` is exclusive. The job records `transcription_scope="padded_clip"`. It retains two clocks on each row: `start/end` for the estimated speaker turn, and `clip_start/clip_end` for what the recognizer actually heard. The text belongs operationally to that request; it can contain words from outside the turn.

The project's [alignment.py](app/diarization/alignment.py) also contains `align_transcript_and_diarization`, `calculate_overlap`, `compute_speaker_overlap_map`, and `find_nearest_speaker`. That alternate workflow can use **already timestamped** transcript segments and speaker intervals to calculate temporal overlap or consider a nearby speaker. It includes warning/fallback paths for missing timing or turns. It is not called by the dashboard worker. Neither this distinction nor the presence of Whisper-related code supplies missing word times to Bodhan's dashboard text.

## 9. Timestamp alignment — detailed explanation

**Worked five-second example.** The following are the question's hypothetical turn times and possible STT answers. The current default padding is 0.20 s per side and the standardized rate is 16,000 Hz.

| Turn and original interval | Audio actually heard | Sample slice | Possible text returned for this request |
|---|---|---|---|
| 0 · SPEAKER_01 · 0.30–1.80 | 0.10–2.00 | [1600, 32000) | Hello my name is Gaurav. |
| 1 · SPEAKER_00 · 2.00–3.20 | 1.80–3.40 | [28800, 54400) | Are you calling about my account? |
| 2 · SPEAKER_01 · 3.40–4.80 | 3.20–5.00 | [51200, 80000) | Yes I am calling regarding your account. |

```text
Source time     0        1        2        3        4        5 s
Turn 0             [ SPEAKER_01   )
Turn 1                            [ SPEAKER_00 )
Turn 2                                         [ SPEAKER_01    )
API request 0   0.10 ─────────── 2.00   → response stored in row 0
API request 1             1.80 ─────────── 3.40   → row 1
API request 2                        3.20 ─────────── 5.00   → row 2
```

The intervals in the table are authoritative for this example. Rows 0 and 1 share 0.20 s of **input audio** even though their original turns do not overlap. The overlap flag is computed from original turn intervals, so a false flag does not rule out padding bleed. Punctuation in an STT response does not create additional timed sentences.

**The 0.30–0.60 s challenge.** For the supplied turns 0.30–0.60, 0.60–1.50, 1.50–2.50, assuming enough audio after the last turn, the requested windows are 0.10–0.80, 0.40–1.70, and 1.30–2.70. The first two clips share **0.40 s**. If the sole input available were the unsegmented string “Hello my name is Gaurav and I am calling you today,” the software could not derive a unique word-to-turn assignment from those three intervals. Many assignments fit the same times. The actual dashboard needs the audio and transcribes these three windows separately. If the first clip returns “Hello my name,” that entire text is attached to the first row; it does not prove that every word fell inside the 0.30 s core.

| Situation | Actual consequence |
|---|---|
| Same words heard in adjacent clips | Separate requests can both return them. There is no word-level deduplication or acoustic source separation. Concatenating the rows preserves any duplicates. |
| Pause or undetected speech | Gaps stay on the original clock. Padding may capture their edges. Speech wholly outside the selected windows can disappear from the transcript. Silence can yield an empty string or an ASR error in content. |
| Mid-sentence change or very short turn | The sentence can split across rows. A 0.30 s turn with 0.40 s total padding can contain more context than core speech. No minimum lexical unit is guaranteed. |
| Two speakers truly overlap | `_detect_overlaps` compares every turn pair. For positive intersection, the two rows get references to each other and the intersecting duration. Totals can accumulate pairwise. Both clips contain the same mono mixture. The flags support review; they cannot unmix it. |
| Wrong boundary, wrong speaker or wrong text | The associated row inherits the error. There is no downstream audio replay by Qwen, dynamic programming, token alignment, forced/CTC alignment, Whisper word alignment, sentence-level forced matching or text-derived timestamp estimation on this path. |

The defensible client claim is **“we locate the source speaker turn for a transcript excerpt.”** Word-accurate attribution and lossless reconstruction across speaker switches have not been demonstrated by this implementation.

## 10. M4.5 speaker role classification

**Business explanation.** An anonymous voice can be tracked throughout a call without knowing whether it belongs to the broker or the client. M4.5 reads what *both* speakers said. An institutional introduction, explanation of a brokerage plan, structured portfolio questions or operational help can support an RM assignment. Discussion of one's own holdings, a request for help or a response to those questions can support a customer assignment. Merely initiating the call, speaking first, speaking longest, using polite language, or mentioning an account is insufficient. Complaint handling and offered solutions are context for operational assistance. There is no separate complaint detector that deterministically assigns roles.

**Execution.** [RoleClassifier.classify_transcript](app/classification/role_classifier.py) takes the in-memory `SpeakerWiseDiarizedTranscript`. Its CLI sibling `classify_file` loads that schema from disk. [build_user_prompt and build_dialogue_transcript](app/classification/role_prompt.py) format the full chronological dialogue, timestamps, speakers, statuses, overlap markers, recording metadata and participation statistics. The system prompt defines `RM`, `CUSTOMER`, `UNKNOWN`, advises caution with overlap and multilingual text, and requests a concise JSON decision for every speaker. The current prompt explicitly asks the model to omit quotations. Older saved outputs can contain quoted evidence.

[QwenLLMClient.complete_json](app/classification/llm_client.py) formats system and user messages as ChatML. Its `generate_completion` sends one joint, non-streaming, OpenAI-compatible HTTP request to the configured vLLM service, default port 7093, `POST /v1/completions`. The configured default is `qwen2.5-14b-instruct`. The current caller allows 1,000 generated tokens. It logs response latency and usage when available. The Python client does not load the model or classify each turn separately. It extracts JSON from the returned text. A single recording may incur extra network attempts on eligible transient failures.

**Local validation happens after inference.** [validate_classification and validate_and_calibrate_speaker_role](app/classification/role_validator.py) enumerate expected speakers, normalize role aliases and confidence labels, check for justification, and enrich every segment by look-up. In the current version substantive reasoning **or** supporting evidence can justify a non-UNKNOWN role. A justification string is not independently verified proof. An omitted speaker defaults to unknown. Fewer than three turns or more than 50% overlapping turns for a speaker raises review and can lower HIGH to MEDIUM. Unknown forces LOW and review. Multiple RMs, multiple customers with no RM, all unknowns, or more than two speakers can trigger recording-level review. An API, parse or validation exception within the protected inference block yields a conservative all-UNKNOWN fallback. Filesystem or schema failures outside it can fail the stage.

```json
{"speaker_id":"SPEAKER_01","role":"RM","reasoning":"Introduces the service and offers account support.","confidence_level":"MEDIUM","requires_manual_review":true}
```

This is an illustrative excerpt of a speaker result. HIGH/MEDIUM/LOW start as model judgments, then deterministic rules may restrict them. They are not calibrated probabilities. A wrongly confident but plausible assignment can survive. A reversed map propagates to every affected segment, which can turn a customer asking about an OTP into an apparent RM request. M5 checks evidence against the role-enriched transcript; a self-consistent upstream reversal can evade that check.

## 11. M5 KPI validation

**Business explanation.** M5 reads the role-labelled call as a whole and writes a finding for each of three policies. The same word can indicate an offer, a refusal, a warning, or an allegation. The speaker and the surrounding response are essential.

1. [FullConversationKPIValidator.validate_file](app/kpi_validation/validator.py) calls [load_transcript](app/kpi_validation/transcript_loader.py) to read the enriched JSON into a `StandardizedTranscript` containing `StandardizedTurn` records. The loader preserves segment IDs when supplied, tolerates several input field variants, and resolves business roles from segment labels or the speaker map/stats. This is a format adapter, not another classifier.
2. [TranscriptPreprocessor.evaluate_quality](app/kpi_validation/transcript_preprocessor.py) inspects speaker coverage, blank turns, role uncertainty, overlaps and inconsistent timing/order, including long gaps. These diagnostics accompany the dialogue. They do not repair or retranscribe it.
3. [format_transcript_lines and build_full_conversation_user_prompt](app/kpi_validation/prompt_builder.py) produce chronological lines such as `Seg #001 [00:02.00 -> 00:03.20] [SPEAKER_00] (CUSTOMER): …`. Overlap, non-success statuses and empty turns are explicit. An optional external allegation is treated as unverified. Dashboard `run` passes no separate allegation.
4. [M5QwenClient.complete](app/kpi_validation/llm_client.py) uses the configured model/base URL, normally the same Qwen service as M4.5, with a different prompt and output contract. It optionally calls `POST /tokenize` for input size, then one logical `POST /v1/completions` for **all three KPIs**. The M5 defaults are temperature 0, top-p 0.95, context 32,768, prompt safety budget 26,000, output allowance 2,500. Tokenizer unavailability can leave preflight unavailable. Client budgets cannot enlarge the served model. A historical restart exposed an 8,192-token limit and the server rejected a request that passed client preflight. [Configuration](app/kpi_validation/config.py)
5. [parse_and_verify_response and verify_quote](app/kpi_validation/response_parser.py) parse findings and check evidence against real turn IDs, roles, speaker labels, timestamps and text. [QualityGate.evaluate](app/kpi_validation/quality_gate.py) derives human-review requirements. Counts and the overall violation flag are based on the resulting findings.
6. The validator persists an [M5ValidationResult](app/kpi_validation/schema.py). A model/context error can yield diagnostic JSON with insufficient-evidence results and failed request metadata. The dashboard requires `processing_metadata.request_status == "SUCCESS"` before Excel generation. A syntactically bad *completion text* inside a successful HTTP response is a different case: the parser can produce conservative findings eligible for reporting with review.

## 12. KPI definitions and evaluation logic

These are the application's audit rules. The detailed descriptions are in [kpi_rules.py](app/kpi_validation/kpi_rules.py); the text the model actually receives is in [prompt_builder.py](app/kpi_validation/prompt_builder.py). They should be reviewed together when explaining current behavior. The dashboard does not load a customer spreadsheet to decide an individual call's policy.

| KPI | Clear violation and required attribution | Compliant or out-of-scope example | Insufficient evidence / review example |
|---|---|---|---|
| `brokerage_reduction` | RM offers or confirms a brokerage benefit conditional on taking insurance or another relevant value-added product. Cite the RM's conditional linkage. | Customer asks for lower brokerage and RM explains standard rates or refuses. Discussing insurance and charges separately is insufficient to establish linkage. | The price concession is inaudible, its condition is unclear, or only the customer mentions it. Verify surrounding turns and speaker roles. |
| `unauthorized_access` | RM requests disclosure of a secret OTP/password/PIN, asks the customer to forward it, or uses the customer's credentials for access. Cite the RM request, action or admission. | Guiding someone to enter their own PIN, warning against sharing an OTP, or asking for permitted identifiers such as Client Code, PAN or DOB is distinguished from obtaining credentials. | “Someone traded on my account” establishes a reported incident. Alone it identifies neither the actor nor the means of access. Freeze/escalation does not establish RM misuse or conclusively refute it. |
| `insurance_misselling` | RM hides the product's insurance identity, misrepresents liquidity/lock-in/surrender conditions, or makes false guarantees for a market-linked product. Cite the product context and specific representation. | Explaining the policy, real restrictions or genuine traditional guaranteed benefits can be compliant. Mentioning an FD comparison or selling assertively alone is insufficient. | The guarantee is audible but the product type is unclear, or overlap obscures “not guaranteed.” Check both dialogue and source audio. |

Each result includes `kpi_name`, `verdict`, numeric `confidence`, `explanation`, `evidence`, `counter_evidence`, `manual_review_required` and `review_reason`. The confidence originates from the model. Schema normalization accepts common percentage values, bounds values to [0,1], rounds, and defaults malformed confidence to 0.5. Confidence cannot substitute for a citation.

| Actual verdict | How to explain it |
|---|---|
| `CONFIRMED_VIOLATION` | Grounded evidence supports that particular prohibited conduct. This is the closest application term to “non-compliant.” |
| `COMPLIANT` | The topic arose and the conduct described was compliant. The prompt asks for counter-evidence showing why. |
| `NOT_APPLICABLE` | The KPI subject did not meaningfully arise. The model should avoid inventing a quote just to populate evidence. |
| `FALSE_POSITIVE` | An external allegation was supplied and the dialogue specifically refutes it. The parser converts this label to COMPLIANT and records a reason when no external allegation was supplied. A customer complaint inside the transcript is distinct from the optional external argument. |
| `INSUFFICIENT_EVIDENCE` | The available dialogue, attribution or integrity checks cannot support a determination. Review is required. |

`MANUAL_REVIEW` is not a sixth verdict. Each KPI and the recording have review indicators. A confirmed finding may require review, and a recording with zero confirmed violations may also require review. There is no separate “fatal violation” severity or automatic sanction in the worker.

## 13. Prompts and LLM reasoning

The system sends **two independent text tasks**. M4.5 asks for conversation roles. M5 supplies the full role-labelled conversation again with a compliance policy; it does not receive the waveform or the model's hidden reasoning from M4.5.

| M5 prompt section, in substance | Effect on the expected answer |
|---|---|
| System identity and responsibility | Frames the model as an HDFC Securities compliance auditor assessing three independent domains. |
| Three KPI-specific rules | Defines the subject, prohibited behavior, safe counterexamples and boundaries. This is where the RM-versus-customer distinction affects meaning. |
| Five verdict definitions and allegation rule | Distinguishes absent topic, observed compliant conduct, insufficient support, confirmed conduct and a refuted external claim. |
| Evidence discipline | Requests exact quotes, source IDs, roles, start/end seconds and explanations. Violation evidence and compliant/refuting counter-evidence are separate arrays. Calls for uncertainty when audio/roles are unclear. |
| Structured response | Requests an overall summary, violation indicator and three independent JSON objects, with confidence, explanation and review fields. Natural-language formatting instructions do not guarantee valid JSON. |
| User message | Supplies recording metadata, role map, diagnostic flags, allegation present/absent, then all numbered turns. Final instruction asks for exactly the required JSON. |

Simplified message layout (a description, not a replacement prompt):

```text
SYSTEM   Audit remit → three rules and boundary cases → five verdicts
         → evidence, confidence and review requirements → output shape
USER     Recording context → role map → quality flags → allegation status
         → chronological annotated dialogue → evaluate all three
ANSWER   Overall summary + per-KPI verdicts, citations and review fields
```

**What the code verifies.** Evidence IDs must point to actual turns. Quote comparison allows exact equality, normalized equality, substring containment and a partial token-overlap check (0.5 threshold relative to the smaller token set). Time discrepancies above 1.0 s and speaker/role mismatches are recorded. Unknown references are tracked as invalid. A proposed confirmed violation without citations or without any verified quote is downgraded to insufficient evidence. Partial quote matches count as verified for this check. Matching words cannot establish whether the model understood negation, whether the quote really proves the policy, or whether the transcript itself was correct.

The quality gate preserves the parser's verdict while adding review flags. Examples include absent RM, single speaker or missing customer, invalid times, more than 40% overlapping turns, over 25% empty turns or over 30% unknown-role turns. Evidence integrity problems, uncertain attribution and overlapping violation evidence can also trigger review. A fluent but contradictory explanation with a valid citation may pass syntactic checks. An auditor still has to interpret it. [Response parser](app/kpi_validation/response_parser.py) · [Quality gate](app/kpi_validation/quality_gate.py)

## 14. Models and libraries

| Stage | Technology | Exact model/library | Purpose in this implementation | Where used |
|---|---|---|---|---|
| UI and web service | JS and Python frameworks | React, Vite, Tailwind, FastAPI, Uvicorn | Build/serve the UI, receive recording bytes and expose job/report endpoints | `frontend/`, `app/main.py`, `app/api/audits.py` |
| Job orchestration | Python library | `concurrent.futures.ThreadPoolExecutor`, `pathlib`, `uuid`, `json`, `time.perf_counter` | Serialize background audits in a process, isolate artifacts and measure elapsed time | `app/api/audits.py` |
| Audio and statistics | Executables and libraries | FFmpeg, FFprobe, SoundFile, `subprocess`, `io.BytesIO` | Decode/resample; inspect streams; read samples; encode padded clips in memory | `app/audio/`, `speaker_wise_transcriber.py` |
| Speaker turns | Hosted model and HTTP client | `pyannote/speaker-diarization-community-1`, Requests/urllib3 | Segment voices and group them under per-call IDs | `pyannote_api_client.py` |
| Clip ASR | Hosted model | `bodhan-ai/indic-transcribe-flex:nemo` | Transcribe Indic call excerpts into text | `speaker_wise_transcriber.py` |
| Text decisions | Hosted LLM, server and protocol | `qwen2.5-14b-instruct`, vLLM-compatible completions, Requests, ChatML | Joint speaker roles and, separately, full-call KPI decisions | `classification/llm_client.py`, `kpi_validation/llm_client.py` |
| Validation/configuration | Python libraries | Pydantic, pydantic-settings, standard JSON parsing, regex | Validate shapes, normalize aliases, read settings, parse model outputs and compare quotes | Schemas, validators and `app/core/config.py` |
| Reporting/observability | Python libraries | openpyxl, logging, RotatingFileHandler | Excel formatting and reconciliation; timestamped console/file records | `excel_reporter.py`, `app/core/logging.py` |
| Development and alternatives | Test and ML tools | pytest, HTTPX; faster-whisper, Sarvam SDK, local pyannote.audio, jiwer | Tests, alternative speech workflows and reference-based benchmarking | `tests/`, `app/benchmark/`, `app/transcription/`, `app/diarization/` |

An API is the calling agreement, vLLM is an inference server, Qwen is a model, ChatML is prompt formatting, and a prompt specifies the task. Algorithms such as interval intersection or quote comparison are local deterministic code. Configuration chooses values such as endpoint, padding and timeout. Package requirements list a broader development environment; Google GenAI and pandas being declared does not add a Gemini inference call or a dataframe stage to `run`. PDF processing is outside this dashboard path. [Core dependencies](requirements.txt) · [Audio/benchmark dependencies](requirements-audio.txt) · [Frontend dependencies](frontend/package.json)

## 15. Complete data flow — the disputed trade

**Hypothetical call, using the question's three utterances.** For illustration, suppose a recorded mono MP3 at 48 kHz contains these three turns. The times below are illustrative turn bounds, not measured times for that dialogue. Standardization writes a 16 kHz mono PCM16 WAV with the same time axis.

| Diarization, in source order | Per-clip STT text | Plausible M4.5 role based on the exchange |
|---|---|---|
| 0 · SPEAKER_01 · 0.30–2.70 | Hello, I am calling regarding your trading account. | RM, supported by the later offer of operational assistance |
| 1 · SPEAKER_00 · 2.90–5.60 | Someone has placed unauthorized trades in my account. | CUSTOMER, reporting an issue on their own account |
| 2 · SPEAKER_01 · 5.90–8.60 | I will freeze the account and escalate the case. | RM, offering an operational response |

The program creates these three time-labelled rows by transcribing three clips. M4.5 can infer the map once and apply it to all rows. With only two RM turns and one customer turn, **both speakers trigger the fewer-than-three-turn review rule** even if the roles look obvious. M5 receives the IDs, times, roles and the actual complaint, with no independent allegation supplied by the dashboard.

A defensible illustrative outcome is insufficient evidence for unauthorized access by this RM. No one requests credentials, admits access, or identifies who placed the trades. An offer to help does not settle what happened before the recording. Brokerage reduction and insurance misselling did not arise. The following is a **projection of final M5 JSON fields** for that interpretation, not a recorded inference or a complete schema fixture:

```json
{
  "has_violations": false,
  "confirmed_violation_count": 0,
  "not_applicable_count": 2,
  "insufficient_evidence_count": 1,
  "manual_review_required": true,
  "kpi_results": [
    {"kpi_name":"brokerage_reduction","verdict":"NOT_APPLICABLE"},
    {"kpi_name":"unauthorized_access","verdict":"INSUFFICIENT_EVIDENCE","explanation":"An unidentified actor is alleged to have traded. The call does not establish credential solicitation or account access by the RM.","manual_review_required":true},
    {"kpi_name":"insurance_misselling","verdict":"NOT_APPLICABLE"}
  ]
}
```

Review the status beside the count. Zero confirmed violations in this example means the call supplies no confirmed violation under these three tests. It does not clear the broader trading incident.

## 16. JSON structures and lineage

The examples below are field projections. Actual outputs include additional metadata. A useful way to audit the pipeline is to follow one `recording_id` across files and one `segment_id` across transcript, roles and KPI evidence.

| Artifact, producer → consumer | Important fields and their meaning |
|---|---|
| STT HTTP result, Bodhan → clip loop | `{"text":"I will escalate the case."}` is sufficient. This endpoint's text alone supplies neither the row number nor the time. The standalone [Bodhan client](app/transcription/bodhan_client.py) can separately save full-file JSON/TXT, parse server-supplied segments/words if present, or represent unsegmented text as one full-duration segment. That convenience does not create word timestamps. |
| Pure diarization, `save_pure_diarization` → inspection / diagnostics | `recording_id, source_file, duration` trace the source; `diarization_provider, diarization_model, diarization_endpoint` identify the service; requested/detected speakers, elapsed time and total segment count describe the run. Each segment has `segment_id, speaker_id, start, end, duration`. No spoken text is needed here. |
| Speaker-aware transcript, `process_recording` → M4.5 | Top-level provider/model/endpoint/language/padding and pipeline type describe production. Counts distinguish successful, empty and failed transcriptions, overlaps and pairs. Timings distinguish diarization, STT and processing. `segments` is the ordered evidence; `speaker_stats` summarizes participation; `full_transcript` joins nonblank text. `status, warnings, created_at` support troubleshooting. |
| Combined segment | `segment_id` is a turn index; `speaker_id` identifies an acoustic group; `speaker_role` starts UNKNOWN. `start, end, duration` are diarized bounds. `clip_start, clip_end, clip_duration, padding_ms, audio_samples` describe model input. `text, transcription_scope, status, error_details, words` describe recognition and its limits. `is_overlapping, overlap_with_segments, overlap_duration_seconds` explain potential contamination. |
| M4.5 model response → validator → role-enriched JSON | Model response has `classification_summary` and `speaker_roles`. Persisted role records carry `speaker_id, role, evidence, reasoning, confidence_level, requires_manual_review, review_reason`. Evidence can be empty under the current concise prompt. The enriched artifact adds provenance, model, timestamp, speaker/turn counts, role-labelled segments, speaker stats and recording-level review reasons. The dashboard does not require a second standalone raw-classification response file. |
| M5 validator → canonical JSON → Excel/UI | `recording_id, source_file, recording_duration_seconds, validation_timestamp, model_name, prompt_version, validation_approach, allegation_context` provide provenance. `input_quality` describes transcript quality. Each KPI has decision, confidence, explanations, evidence/counter-evidence and review state. Summary, five verdict counts, overall violation indicator, review reasons and integrity issues support triage. |
| Evidence item and processing metadata | Evidence links to a turn via `segment_id`, with speaker ID/role, start/end seconds, quote and explanation. Additional fields can retain generated/source text, verification status and speaker/time mismatch details. Metadata holds latency, input/output/total token counts when known, usage source, context budget and utilization, request status and error. |
| Job JSON → UI | UUID `id`, original `name`, byte `size`, creation time, `status` and integer `stage` track execution. Completion adds `review` and compact `results` with `name, verdict`; failures add `error`. The detailed evidence lives in the M5 result, not the job list. |

**One real artifact chain.** For the November 21 example, use `output/dashboard/da22e187-f3d4-4cef-9b2d-871d0c1b94e8/`. Look at `source.mpeg`, `audio/`, `transcript/`, `roles/`, `*_m5_validation.json`, `job.json`, and `report.xlsx`. For the pure turn list see section 7. The role/classification output here is historical; newer prompts omit long evidence quotations. [Speaker schema](app/diarization/speaker_wise_schema.py) · [Role schema](app/classification/role_schema.py) · [KPI schema](app/kpi_validation/schema.py)

**Excel semantics.** One row per confirmed violated KPI, or a summary row for a recording with none confirmed. The 13 columns cover recording ID, audit date, duration, violated KPI, AI verdict, confidence, justification, evidence present, evidence timestamp, speaker, evidence quote, manual review status and warnings. The workbook's `NO_VIOLATION` summary is a reporting convention. The canonical JSON preserves individual distinctions such as NOT_APPLICABLE or INSUFFICIENT_EVIDENCE. Dashboard files are per job; the reporter also supports consolidating and reconciling results.

## 17. Error handling

| Failure or uncertainty | What the running application does | What the reader sees |
|---|---|---|
| Unsupported upload, empty or oversized body | API validates binary content type, suffix and streamed size. A failed partial upload is cleaned up. | HTTP error before a queued audit. A valid suffix with corrupt bytes can still pass intake. |
| Corrupt recording, missing FFmpeg, unusable WAV | File checks, subprocess exceptions, decoder failure or WAV validation stop the job. | Worker catches the exception, logs traceback and saves Failed with the current stage and a user-facing message. |
| Pyannote unreachable, bad response, no turns | Eligible transient errors can be retried. Non-success or invalid JSON can raise an API error. No usable segments fails the worker's transcript check. | No completed classification/report for that run. Auxiliary pure-diarization export has its own error handling. |
| STT request fails or result is blank | Handled transport/HTTP/JSON failures yield FAILED for that clip; blank text yields EMPTY. The loop records details and can continue. Unexpected response shapes or local I/O errors may propagate. | Some failed clips and some successes yield PARTIAL. If none succeed and at least one fails, the transcript is FAILED. With zero failures, transcript-level SUCCESS can include empty clips, even an all-empty set of nonzero turns; inspect counts and quality flags. |
| Inaccurate recognition or inconsistent diarization labels | A plausible wrong word typically has no error flag. ID normalization fixes spelling conventions, not speaker merges/splits. | A clean run can still misattribute words or people. Review audio around the evidence interval. |
| M4.5 invalid JSON, timeout, omitted speaker, conflicting roles | Protected inference/validation failures generate UNKNOWN + review; missing entries get conservative defaults. Known conflicts and low support raise review. | The pipeline can continue to M5 with uncertainty. A bad file/schema or filesystem error can instead stop the job. |
| M5 long prompt or server failure | Excessive preflight count can trigger `CONTEXT_BUDGET_EXCEEDED`; request failure can produce `FAILED` metadata. No silent full-transcript truncation in this path. | Diagnostic M5 output can exist even though the HTTP job is Failed and no report download is available. |
| M5 malformed text, missing KPI or invalid verdict | Parser can construct conservative missing/invalid results. Known aliases are normalized; an unrecognized verdict becomes INSUFFICIENT_EVIDENCE. | Review can be required even after a successful request. JSON decoding the HTTP envelope and obtaining a reliable KPI decision are different events. |
| Bad evidence or low-quality call | Invalid segment IDs, mismatched roles/times, unverified quotes, heavy overlap, missing roles and other quality signals feed the parser and quality gate. | Corrected or downgraded findings where specified, plus explicit review/integrity flags. Several speakers or unknown roles deserve attention even if Excel is produced. |
| Disk error, existing output, restart | Multiple writers use temporary files and replacement; standalone paths can refuse overwrite. The worker marks uncaught exceptions Failed. At startup `mark_interrupted` marks persisted queued/processing jobs Failed. | Previously saved source/intermediates may remain. There is no durable job resumption in this worker. Multiple API instances sharing an output root can interfere with interruption detection. |

## 18. Limitations and operating boundaries

- **Evidence is traceable to an estimated turn.** Audio error, speaker error, ASR error, role error and policy error are distinct. Good JSON formatting cannot detect all five.
- **There is no blanket accuracy number.** Judge diarization boundaries/confusion against annotated audio, ASR word/character error against reference text, speaker roles against human mappings, and KPI findings against independent adjudication. Track false accusations, missed violations, coverage and human-review volume separately. Existing evaluators are tools, not a validation certificate.
- **Performance depends on the endpoints.** A saved KPI 6 run spent 29.97 s classifying roles, with 6,246 input tokens and 225 output tokens. That run failed in M5 because of context limits. An older run spent 244.66 s awaiting a role completion that produced malformed JSON. Different prompts/deployments and outcomes make these examples unsuitable as a service-level guarantee. The single worker, sequential per-turn HTTP requests and full-conversation context all affect capacity.
- **Access and privacy depend on the deployment.** Uploaded audio, extracted WAV, transcript, roles, evidence, reports and logs are sensitive. The default clients use configurable HTTP services; raw audio leaves the web process for diarization, clips for ASR, and text for inference. The route definitions show no per-user authorization on audit listings/downloads. CORS is browser policy. UUIDs, localhost binding and ignored Git paths do not establish client isolation, encryption, a retention policy or secure deletion. Reverse proxies, VPN protection, TLS, server retention and model-host access controls require separate deployment evidence.
- **The decision scope is finite.** Three configured conversational policies are evaluated. No trade ledger, customer authentication history, product prospectus or independent proof of a disputed transaction is queried on this path. Report completion is distinct from human sign-off.

## 19. Architecture diagram

```mermaid
flowchart TD
    ui["React upload"] --> intake["FastAPI upload and file-backed job"]
    intake --> source["Original audio retained"]
    source --> wav["FFmpeg mono 16 kHz PCM16 WAV"]
    wav --> diar["Pyannote Community-1 service"]
    diar --> turns["Ordered anonymous turns and estimated times"]
    turns --> clip["Loop over turns: pad and slice the WAV"]
    wav --> clip
    clip --> stt["Bodhan service: text for this clip"]
    stt --> combined["Associate clip response with its source turn"]
    turns --> combined
    combined --> roles["M4.5 Qwen: joint role mapping"]
    roles --> enriched["Role-enriched transcript and review flags"]
    enriched --> mFive["M5 Qwen: three independent policy findings"]
    mFive --> verify["Verify citations and apply quality gate"]
    verify --> result["Canonical M5 result JSON"]
    result --> excel["Excel report for successful M5 requests"]
    excel --> dashboard["Dashboard results and review indicator"]
    result --> failure["Failed job if M5 request failed"]
```

The loop between a timestamped turn and its text response is the integration point. Manual review is represented by flags and reasons in artifacts/UI; the diagram does not presume a separate human case-management service.

## 20. Client presentation script

### A. Two-minute overview

“When a call arrives, we keep the original and prepare a standard listening copy. Our first question is who spoke when. The diarization service identifies stretches of speech belonging to anonymous speakers. At this point calling someone Speaker 0 tells us nothing about whether they work for HDFC Securities.

“Next we take each stretch, add a small amount of audio around its edges and ask the speech recognizer what it heard. Each answer stays attached to the piece of the recording that produced it. That gives a reviewer somewhere to listen. It doesn't give an exact timestamp for every word, particularly when people interrupt each other.

“Once we have the conversation, a language model looks across both sides and assigns the likely relationship manager and customer roles. A second evaluation applies three policies: brokerage concessions linked to a product purchase, improper credential handling or account access, and insurance misselling. A customer describing an incident and an RM committing misconduct are different claims. The audit looks for dialogue that supports the precise claim.

“Finally the system checks the model's cited turns and quotes, records uncertainties, and produces a structured result and an Excel report when processing succeeds. A reviewer can see which policies were applicable, what evidence was found, and which calls need attention. That combination of a finding, its source and its limitations is what makes the system useful for audit review.”

### B. Five-minute technical overview with demonstration cues

**Minute 1 — show the recording and the job.** “The React page sends a named binary upload. FastAPI saves it under a unique job ID and returns immediately. The worker progresses through five stages, and the page polls for updates. We retain an original and a standardized copy, so the audit remains connected to the source. For the KPI 6 example the file happens to contain mono 48 kHz MP3 audio even though its extension is MPEG. FFmpeg decodes it to mono 16 kHz WAV. This changes how the sound is represented while preserving the time axis.” Show `source.mpeg` and `audio/` in the job folder.

**Minute 2 — show a real turn.** “Pyannote receives the complete WAV once and estimates anonymous speaker intervals. In the saved example, Speaker 0's first turn begins at 1.972 seconds and ends at 7.186. Speaker 1's next turn begins at 7.844. These are model boundaries. We cut each turn with 200 milliseconds of default padding on either side, bounded by the recording. Bodhan receives the extracted WAV and returns text. The request we made tells us exactly which clip produced the text. It doesn't tell us which sample produced a particular syllable.” Show the turn and its clip bounds side by side.

**Minute 3 — show a role-enriched turn.** “A speaker ID follows an anonymous voice within one call. To infer its business role we pass all turns together to Qwen, including timing, overlaps and who said what. An institutional introduction plus operational guidance is stronger evidence than speaking first. A customer describing their own account is different from an RM advising them. Local checks downgrade unsupported assignments and flag short, overlapping or contradictory cases. A low-evidence call can continue with unknown roles. That information must travel downstream because an incorrect map can reverse who apparently asked for a secret.” Compare the same segment before and after assigning the role.

**Minute 4 — show a policy decision and its source.** “M5 receives numbered, role-labelled turns, the three policies and diagnostic flags. Consider a customer saying somebody traded on their account. That is reason to investigate. It does not identify the actor or establish that this RM sought an OTP. The model must distinguish a customer complaint, a staff member offering help and actual conduct that meets the rule. The application checks that cited IDs exist, compares quotes with transcript text, and checks the claimed time and speaker. A quote can genuinely occur and still be interpreted incorrectly, so reviewers need both the surrounding dialogue and the audio.”

**Minute 5 — show the report and its caveats.** “For each policy the JSON distinguishes confirmed, compliant, inapplicable, refuted external allegation and insufficient evidence. Review is a separate decision. The Excel view summarizes the results, and the detailed JSON retains evidence, diagnostics and token metadata. We also log timing so operators can distinguish a slow speech service from a long model completion or a rejected request. One completed stage does not imply the entire audit succeeded. A failed request and an uncertain business finding are reported differently.” Close by showing one review reason and tracing it to a source turn.

### C. Technical follow-up and D. end-to-end case

For a developer demonstration, use sections 3–9 to work from the worker to the sample-index formula, sections 10–13 to follow semantic decisions into deterministic checks, and section 16 to inspect the artifacts. For a client case, use the disputed trade in section 15. Ask the audience to identify which individual allegedly traded. The recording does not supply that answer. This illustrates why a fully functioning pipeline can reasonably return insufficient evidence.

## 21. Technical Q&A

1. **What is the system's unit of work?** One uploaded recording becomes one job with a UUID. An audit can yield three different KPI verdicts and one overall review indicator.
2. **Why keep the original?** FFmpeg produces a derivative with a standard clock and format. The original remains available for source inspection, disputes or a fresh conversion.
3. **Does an MPEG extension guarantee a specific codec?** No. FFmpeg detects the stream. The inspected KPI 6 file actually contained MP3 audio.
4. **Why 16 kHz mono?** The speech path validates that format and uses it to convert seconds to sample indexes. Mixing channels simplifies processing but can remove useful stereo separation.
5. **Does resampling speed up the conversation?** Correct resampling preserves duration. Changing only a file's declared playback rate would change perceived speed and break the relationship to source timestamps.
6. **Is silence removed or noise cleaned?** The active conversion command does neither explicitly. Pauses remain on the clock, and noise can impair both segmentation and recognition.
7. **Who produces timestamps?** Pyannote provides speaker-turn start and end. Python calculates padded clip times. The active Bodhan adapter consumes text only.
8. **What does Speaker 0 mean?** It is a per-recording speaker label. It is neither a customer ID nor evidence that the person is the RM.
9. **Is the model identifying a known person?** There is no enrolment/template comparison here. Grouping similar speech within one call and authenticating an individual's identity are different tasks.
10. **Where do ASR and diarization run?** The dashboard calls separate configurable HTTP services. Python handles orchestration, clipping, assembly and persistence locally.
11. **Why use Bodhan for these recordings?** Its published language and code-mixed capabilities suit Indic speech and the project has a compatible service. The repository alone cannot establish the team's procurement rationale or superiority on these calls.
12. **Does specifying Hindi guarantee good Hinglish or Gujarati?** No. The language argument influences the request. Actual performance depends on the served model, mode, speaker, acoustics and domain vocabulary.
13. **How can text with no timestamps get a speaker?** The application already knows which speaker turn it sliced. It attaches the returned text to that turn's ID.
14. **Could this split a pre-existing full-call plain-text transcript accurately?** Plain text and speaker intervals alone are insufficient. The active method requires the source sound so it can recognize one clip at a time.
15. **Is the evidence timestamp word-accurate?** It identifies a turn. A quote may be a short substring of a longer turn and may even reflect neighboring speech admitted by padding.
16. **Why add padding?** Boundaries often cut consonants or a syllable in half. Context can help ASR while also increasing the chance of adjacent-speaker bleed.
17. **Can two rows contain the same word?** Yes. Their padded clips can share samples and the system has no acoustic or word-level deduplicator.
18. **Does overlap detection separate voices?** It measures intersection of turn intervals and flags potentially contaminated evidence. The recognizer still hears a mono mixture.
19. **What happens to short acknowledgments?** A tiny clip may contain silence, neighboring words or a usable “yes.” A speaker with few turns has weaker attribution and can be flagged for review.
20. **Why use an LLM for roles?** The distinction is semantic: who offers brokerage services and who describes their own holdings. A cluster number or talk-time statistic cannot establish that distinction.
21. **Are roles inferred independently turn by turn?** One model request considers the entire conversation and all speakers. Local code applies the speaker-level map to each segment.
22. **Can both speakers receive plausible but reversed roles?** Yes. Format checks cannot detect every semantic swap. The risk is greatest where introductions are missing, speakers quote each other, or diarization merged voices.
23. **What do HIGH and 0.9 mean?** HIGH is a categorical M4.5 judgment subject to rule adjustments. A numeric M5 score reflects model confidence normalized to a range. Neither is a measured probability of correctness.
24. **Why define compliant examples in the policy prompt?** The same words can represent a prohibited request or a warning. A prompt that distinguishes “share the OTP” from “never share it” gives the model a policy boundary.
25. **Can mentioning brokerage and insurance establish a violation?** The rule requires an inducement or conditional link attributable to the RM. Two topics appearing in the same call are insufficient.
26. **Is an unauthorized trade proof of unauthorized access by this RM?** No. Trade execution, account access and credential solicitation are distinct. Additional evidence must connect the conduct to the person.
27. **Is every “guarantee” insurance misselling?** The policy depends on product type and what was represented. Genuine guaranteed benefits and false guarantees on market-linked investments need different interpretations.
28. **What is a false positive here?** The formal verdict refers to a supplied external allegation specifically refuted by dialogue. In model evaluation, “false positive” can also mean an incorrect automated accusation; those are different uses of the phrase.
29. **How can a violation be missed?** ASR may omit a negation or offer, diarization may misassign the turn, roles may be swapped, or the LLM may overlook the relevant condition. Review of known negative and positive calls is needed to estimate this.
30. **How are fabricated quotes caught?** The parser compares source segment ID, text, role and time. It flags or downgrades unsupported claims. Partial lexical matching means a plausible but misleading excerpt can still pass.
31. **Does successful processing mean the call is compliant?** No. Successful processing means artifacts were generated. Verdicts and human-review requirements are separate output fields.
32. **What if the call is too long for the model?** M5 attempts a token-budget preflight. The server may still reject input plus output reservation, yielding a failed request and diagnostic metadata. This path does not transparently summarize away missing context.
33. **Can work scale across recordings?** This dashboard has one in-process worker. Remote services may have their own concurrency, but the current worker handles one audit at a time and transcribes its clips sequentially.
34. **How should timing be explained?** Separate audio conversion, diarization, sequential STT, role inference, M5 and report generation. Network and server queueing can contribute to stage wall time; failed runs are unsuitable as completed throughput measurements.
35. **Who can see the call data?** The application stores artifacts locally and transfers audio or text to configured inference hosts. Actual network access, authentication, encryption and retention require deployment verification. CORS alone does not protect records.
36. **How should accuracy or a model choice be defended to a client?** Present labelled evaluation results by language, acoustic condition and policy, with review rates and role reversals. Describe the present design and evidence. This walkthrough provides neither a production accuracy guarantee nor comparative proof that a chosen model is best.

## 22. Glossary of technical terms

| Term | Meaning in this system |
|---|---|
| ASR / STT | Automatic speech recognition or speech-to-text. Produces text from a sound clip. |
| PCM / sample rate / bit depth | Numeric waveform representation, samples per second and the resolution of each sample. |
| Diarization / turn | Grouping speech by anonymous speaker and time; one estimated interval belonging to a speaker. |
| VAD | Voice activity detection: estimating speech versus nonspeech. The dashboard consumes service turns rather than running a separate VAD step. |
| Context padding | Sound before and after a turn supplied to the recognizer to reduce clipped edges. |
| Alignment / forced alignment | Association with time. Forced alignment estimates where a known sequence occurs in audio; this dashboard instead associates a clip response with its source turn. |
| Encoder / decoder / token | Components that represent input and generate output pieces. Audio-model tokens and LLM tokens serve different tasks. |
| ChatML / inference endpoint | Message framing for the text model and the network interface through which a service performs predictions. |
| RM / role enrichment | Relationship manager and the addition of a business label to each anonymous speaker's turns. |
| Context window / output budget | The server's supported token capacity and the portion requested for an answer. A client default cannot establish actual server capacity. |
| Evidence / counter-evidence | Cited transcript material supporting a finding or demonstrating compliant/refuting conduct. |
| Manual review / quality gate | A human attention flag and the deterministic rules that set it from ambiguity, attribution or evidence-integrity issues. |
| WER / CER | Word/character error rate against a reference transcript. These measure text transcription, not speaker identity or policy correctness. |
| Provenance | The IDs, files, model names, source intervals and metadata that allow a reviewer to trace a finding back to the call. |
