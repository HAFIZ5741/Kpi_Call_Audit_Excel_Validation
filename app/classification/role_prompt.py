"""
Prompt Construction Module for M4.5 Speaker Role Classification.

Builds structured prompts for Qwen 2.5 Instruct to perform contextual,
evidence-based speaker role classification (RM vs CUSTOMER vs UNKNOWN).

Guiding Principles:
- Multi-lingual handling: Hindi (Devanagari & Roman Hinglish), English, Gujarati.
- Contextual analysis: Evaluates introductions, institutional authority, advice,
  questions, confirmations across the full conversation.
- Anti-sequence bias: Explicitly forbids assuming SPEAKER_00 is RM or that the first speaker is RM.
- Overlap awareness: Clearly marks overlapping turns as uncertain evidence to guard against bleed.
- Conservative fallback: Instructs LLM to assign UNKNOWN and request review when ambiguous.
"""

from typing import Any, Dict, List, Optional
from app.diarization.speaker_wise_schema import SpeakerWiseDiarizedTranscript, SpeakerWiseSegment


SYSTEM_PROMPT = """You are a senior financial compliance auditor analyzing transcribed customer service and advisory telephone calls for HDFC Securities.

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
- OVERLAP CAUTION: Turns marked with [OVERLAP] contain joint speech and are not attributed to either speaker individually. Do NOT use their words to decide either speaker's role.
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
"""


def build_dialogue_transcript(segments: List[SpeakerWiseSegment]) -> str:
    """
    Format segments into a clean chronological transcript with timestamps,
    speaker labels, and overlap annotations.
    """
    lines = []
    for seg in segments:
        st_m, st_s = divmod(seg.start, 60)
        en_m, en_s = divmod(seg.end, 60)
        time_str = f"[{int(st_m):02d}:{st_s:05.2f} -> {int(en_m):02d}:{en_s:05.2f}]"

        overlap_annotation = " [OVERLAP - Joint speech, individual attribution unavailable]" if seg.is_overlapping else ""
        status_annotation = f" [{seg.status}]" if seg.status != "SUCCESS" else ""

        text_content = seg.text.strip() if seg.text else "[NO SPEECH DETECTED]"
        display_speaker = " + ".join(seg.speaker_ids) if len(seg.speaker_ids) > 1 else seg.speaker_id
        lines.append(f"{time_str} {display_speaker}{overlap_annotation}{status_annotation}: {text_content}")

    return "\n".join(lines)


def build_user_prompt(transcript: SpeakerWiseDiarizedTranscript) -> str:
    """
    Construct the complete user prompt from the speaker-wise diarized transcript.
    """
    speakers_list = transcript.speaker_ids
    total_turns = len(transcript.segments)
    duration = transcript.duration

    stats_summary = []
    for spk in transcript.speaker_stats:
        stats_summary.append(
            f"  - {spk.speaker_id}: {spk.total_segments} turns, "
            f"{spk.total_words} words, {spk.total_talk_time_seconds:.1f}s speaking time ({spk.talk_time_percentage:.1f}%)"
        )
    stats_str = "\n".join(stats_summary)

    dialogue_str = build_dialogue_transcript(transcript.segments)

    prompt = f"""Please analyze the following call recording transcript and determine the business role (RM, CUSTOMER, or UNKNOWN) for each identified speaker.

RECORDING METADATA:
- Recording ID: {transcript.recording_id}
- Source File: {transcript.source_file}
- Duration: {duration:.2f} seconds
- Total Turns: {total_turns}
- Overlapping Turns: {transcript.overlapping_segments_count} turns ({transcript.overlapping_pairs_count} pairs)
- Identified Speakers ({len(speakers_list)}): {', '.join(speakers_list)}

SPEAKER PARTICIPATION STATS:
{stats_str}

CONVERSATION TRANSCRIPT:
--------------------------------------------------
{dialogue_str}
--------------------------------------------------

Provide your role classification output strictly in the requested JSON format.
"""
    return prompt
