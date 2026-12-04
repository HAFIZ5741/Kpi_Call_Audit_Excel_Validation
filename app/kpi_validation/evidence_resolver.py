"""Offline v1 quote locator. All offsets are half-open Python string indices.

Compare NFC text and folded whitespace. Preserve case, punctuation, and word
order. Match whole lexical units; internal financial punctuation is significant.
An eligible location establishes only where the quoted text occurs.
"""
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass

SCHEMA_VERSION = 1
POLICY_VERSION = "1.0"
# Keep financial tokens such as -1,250.50, AT&T and ABC-01 indivisible.
# Separate unambiguous sentence delimiters so an excerpt may end before them.
UNITS = re.compile(r'\s+|[।॥!?"“”();:\[\]]|[.,](?=\s|$)|(?:[^\s।॥!?"“”();:\[\].,]|[.,](?!\s|$))+')


@dataclass(frozen=True)
class Claim:
    recording_id: str
    kpi: str
    kind: str
    ordinal: int
    quote: object
    segment_hint: object = None
    legacy_times: object = None
    speaker_hint: object = None
    role_hint: object = None


@dataclass(frozen=True)
class Unit:
    value: str | None
    row: int
    start: int
    end: int


@dataclass(frozen=True)
class Index:
    recording_id: str
    reference: str
    sha256: str
    turns: tuple
    units: tuple
    issues: tuple
    overlap_ids: tuple


def units(text, row):
    return [Unit(" " if m[0].isspace() else unicodedata.normalize("NFC", m[0]),
                 row, m.start(), m.end()) for m in UNITS.finditer(text)]


def valid_id(value):
    return type(value) is int and value >= 0


def seconds(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def build_index(recording_id, transcript, *, reference, sha256):
    if not recording_id or transcript.get("recording_id") != recording_id:
        raise ValueError("Transcript recording identity mismatch")
    turns = transcript.get("segments")
    if not isinstance(turns, list) or not turns:
        raise ValueError("Expected non-empty role transcript segments")
    issues = []
    duration = transcript.get("duration")
    if duration is not None and not seconds(duration):
        issues.append("Invalid recording duration")
    ids = Counter(t["segment_id"] for t in turns if isinstance(t, dict) and valid_id(t.get("segment_id")))
    stream = []
    overlaps = [set() for _ in turns]
    intervals = []
    for row, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError(f"Malformed source row {row}")
        sid = turn.get("segment_id")
        errors = []
        if not valid_id(sid) or ids[sid] != 1:
            errors.append("missing, invalid or duplicate ID")
        start, end = turn.get("start"), turn.get("end")
        if not seconds(start) or not seconds(end) or end <= start or (seconds(duration) and end > duration):
            errors.append("invalid source interval")
        elif valid_id(sid):
            intervals.append((start, end, row, sid))
        if turn.get("speaker_role") not in ("CUSTOMER", "RM", "UNKNOWN"):
            errors.append("invalid or missing role")
        if not isinstance(turn.get("speaker_id"), str) or not turn["speaker_id"].strip():
            errors.append("missing speaker")
        partners = turn.get("overlap_with_segments", [])
        if not isinstance(partners, list) or any(not valid_id(i) or i not in ids or i == sid for i in partners):
            errors.append("invalid overlap metadata")
        else:
            overlaps[row].update(partners)
        if type(turn.get("is_overlapping", False)) is not bool:
            errors.append("invalid overlap flag")
        text = turn.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append("missing text")
            # A barrier prevents a proposed span from crossing a missing turn.
            stream.append(Unit(None, row, 0, 0))
        else:
            tokens = units(text, row)
            if tokens[0].value == " ":
                tokens.pop(0)
            if tokens[-1].value == " ":
                tokens.pop()
            if row:
                stream.append(Unit(" ", -1, 0, 0))
            stream.extend(tokens)
        issues.extend(f"row {row}: {e}" for e in errors)
    # Time intersection also exposes overlap when source labels are absent.
    active = []
    for start, end, row, sid in sorted(intervals):
        active = [(stop, other, oid) for stop, other, oid in active if stop > start]
        for _, other, oid in active:
            overlaps[row].add(oid)
            overlaps[other].add(sid)
        active.append((end, row, sid))
    return Index(recording_id, reference, sha256, tuple(turns), tuple(stream),
                 tuple(issues), tuple(tuple(sorted(group)) for group in overlaps))


def candidate(index, occurrence, quote):
    spans = []
    for token in occurrence:
        if token.row < 0:
            continue
        if spans and spans[-1]["row"] == token.row:
            spans[-1]["end_offset"] = token.end
            continue
        t = index.turns[token.row]
        spans.append(dict(row=token.row, segment_id=t.get("segment_id"), start_offset=token.start,
                          end_offset=token.end, start_seconds=t.get("start"), end_seconds=t.get("end"),
                          speaker_id=t.get("speaker_id"), role=t.get("speaker_role"),
                          source_overlap_flag=t.get("is_overlapping"),
                          overlap_ids=list(index.overlap_ids[token.row])))
    for span in spans:
        text = index.turns[span["row"]]["text"]
        span["source_quote"] = text[span["start_offset"]:span["end_offset"]]
    if len(spans) > 1:
        method = "MULTI_TURN"
        reason = "Consecutive turn slices match in transcript order; inspect attribution and gaps."
    elif spans[0]["source_quote"] != quote:
        method = "NORMALIZED"
        reason = "NFC and whitespace comparison locates this source slice."
    else:
        method = "EXACT_FULL_TURN" if text == quote else "EXACT_EXCERPT"
        reason = "Literal source slice equals the model quote."
    return dict(method=method, reliability=method, spans=spans, reason=reason)


def resolve(index, claim):
    if claim.recording_id != index.recording_id:
        raise ValueError("Claim recording identity mismatch")
    quote = claim.quote
    valid = (isinstance(quote, str) and quote.strip() and claim.kind in ("support", "counter_evidence")
             and isinstance(claim.kpi, str) and claim.kpi.strip() and valid_id(claim.ordinal))
    candidates = []
    reasons = list(index.issues)
    if valid:
        needle = [u.value for u in units(quote.strip(), -1)]
        size = len(needle)
        for i, token in enumerate(index.units):
            if token.value == needle[0]:
                occurrence = index.units[i:i + size]
                if [u.value for u in occurrence] == needle:
                    candidates.append(candidate(index, occurrence, quote))
    spans = [s for c in candidates for s in c["spans"]]
    if isinstance(claim.legacy_times, dict):
        for span in spans:
            deltas = {}
            for endpoint in ("start", "end"):
                try:
                    claimed = float(claim.legacy_times.get(endpoint))
                except (TypeError, ValueError, OverflowError):
                    continue
                source = span[endpoint + "_seconds"]
                if math.isfinite(claimed) and seconds(source):
                    deltas[endpoint] = round(claimed - source, 6)
            span["legacy_minus_source_seconds"] = deltas
    hint = claim.segment_hint
    source_ids = [t.get("segment_id") for t in index.turns]
    invalid_hint = hint is not None and (not valid_id(hint) or hint not in source_ids)
    conflict = hint is not None and spans and all(s["segment_id"] != hint for s in spans)
    if invalid_hint:
        reasons.append("INVALID_HINT")
    if conflict:
        reasons.append("HINT_DISAGREES")
    if len({s["speaker_id"] for s in spans if isinstance(s["speaker_id"], str)}) > 1:
        reasons.append("CROSS_SPEAKER")
    if any(s["source_overlap_flag"] or s["overlap_ids"] for s in spans):
        reasons.append("OVERLAPPING_SPEECH")
    if any(s["role"] not in ("RM", "CUSTOMER") for s in spans):
        reasons.append("UNKNOWN_ATTRIBUTION")
    if any((claim.speaker_hint is not None and s["speaker_id"] != claim.speaker_hint)
           or (claim.role_hint is not None and s["role"] != claim.role_hint) for s in spans):
        reasons.append("SPEAKER_HINT_DISAGREES")
    if valid and (len(quote.split()) < 3 or not any(c.isalpha() for c in quote)
                  or set(quote.split()) <= {"हाँ", "जी", "ठीक", "है", "हम्म"}):
        reasons.append("LOW_SPECIFICITY")
    if any(len(c["spans"]) > 1 for c in candidates):
        reasons.append("MULTI_TURN")
    if not valid:
        status = "INVALID_CLAIM"
    elif index.issues:
        status = "INCOMPLETE_SEARCH"
    elif not candidates:
        status = "NO_MATCH"
    elif len(candidates) > 1:
        status = "AMBIGUOUS"
    elif invalid_hint or conflict:
        status = "CONFLICTING_HINT"
    else:
        status = "UNIQUE_MATCH"
    eligible = status == "UNIQUE_MATCH" and not reasons
    return dict(schema_version=SCHEMA_VERSION, policy_version=POLICY_VERSION, claim=asdict(claim),
                transcript_reference=index.reference, transcript_sha256=index.sha256,
                resolution_status=status, search_complete=bool(valid and not index.issues),
                source_issues=list(index.issues), candidate_count=len(candidates), candidates=candidates,
                integrity_status="LOCATED" if eligible else "REVIEW_REQUIRED",
                resolved_segment_ids=[spans[0]["segment_id"]] if eligible else [],
                review_reasons=reasons + ([status] if status != "UNIQUE_MATCH" else []))
