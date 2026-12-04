"""Validate ID-only extraction and bind evidence to immutable source turns."""

from copy import deepcopy

from app.kpi_validation.decision_engine import ALLOWED_FACTS, FACT_MEANINGS


def object_schema(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def extraction_schema(name, ids, allegation):
    citations = dict(type="array", items=dict(type="integer", enum=ids))
    fact = {"anyOf": [
        object_schema(dict(value=dict(type="string", enum=["YES", "NO"]), segments=dict(citations, minItems=1))),
        object_schema(dict(value=dict(type="string", enum=["UNKNOWN"]), segments=dict(citations, maxItems=0))),
    ]}
    keys = ALLOWED_FACTS[name] if allegation else ALLOWED_FACTS[name] - {"allegation_refuted"}
    event = object_schema(dict(description=dict(type="string"), material_conflict=dict(type="boolean"),
                               supporting_context=citations, counter_evidence=citations,
                               unresolved_facts=dict(type="array", items=dict(type="string")),
                               facts=object_schema({key: fact for key in sorted(keys)})))
    return object_schema(dict(events=dict(type="array", items=event)))


def expand_events(name, data):
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        raise ValueError("Expected structured events")
    events = deepcopy(data["events"])
    for event in events:
        for field in ("supporting_context", "counter_evidence"):
            event[field] = [{"segment_id": i} for i in event[field]]
        event["facts"] = [dict(name=k, value=f["value"], citations=[{"segment_id": i} for i in f["segments"]])
                          for k, f in event["facts"].items()]
    return {"kpi_results": [dict(kpi_name=name, topic="PRESENT" if events else "ABSENT", events=events)]}


def compact_schema(name, ids, allegation):
    keys = sorted(ALLOWED_FACTS[name] - (set() if allegation else {"allegation_refuted"}))
    ref = dict(type="integer", enum=ids)
    # Each populated field cites a source that establishes this policy fact.
    # Empty fields explicitly represent unknown. Code supplies the full fact inventory.
    event = object_schema(dict(action=dict(type="string"), evidence=object_schema({
        key: dict(type="array", items=ref, maxItems=4) for key in keys}),
        contrary=dict(type="array", items=ref), uncertain=dict(type="boolean")))
    return object_schema(dict(events=dict(type="array", items=event)))


def bind_row(raw, name, transcript):
    rows = raw.get("kpi_results") if isinstance(raw, dict) else None
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict) or rows[0].get("kpi_name") != name:
        raise ValueError("Return exactly one row for the requested KPI")
    row = deepcopy(rows[0])
    events = row.get("events")
    if row.get("topic") not in ("PRESENT", "ABSENT") or not isinstance(events, list):
        raise ValueError("topic and events are required")
    if (row["topic"] == "ABSENT" and events) or (row["topic"] == "PRESENT" and not events):
        raise ValueError("ABSENT requires no events; PRESENT requires at least one")
    turns = {t.segment_id: t for t in transcript.segments}

    def bind(refs, label):
        if not isinstance(refs, list):
            raise ValueError(f"{label}: citations must be a list of segment-ID objects")
        bound = []
        for ref in refs:
            if not isinstance(ref, dict) or type(ref.get("segment_id")) is not int:
                raise ValueError(f"{label}: segment_id must be an integer")
            turn = turns.get(ref["segment_id"])
            if turn is None or turn.status != "SUCCESS" or turn.speaker_role == "UNKNOWN" or not (turn.text or "").strip():
                raise ValueError(f"{label}: unusable source segment {ref['segment_id']}")
            # Quotes, roles and explanations supplied by the extractor are never authoritative.
            bound.append(dict(segment_id=turn.segment_id, speaker_role=turn.speaker_role,
                              exact_quote=turn.text, evidence_explanation=label))
        return bound

    required = ALLOWED_FACTS[name] - {"allegation_refuted"}
    for index, event in enumerate(events):
        if not isinstance(event, dict) or not isinstance(event.get("description"), str) or not event["description"].strip():
            raise ValueError(f"event {index}: description is required")
        if type(event.get("material_conflict")) is not bool:
            raise ValueError(f"event {index}: material_conflict must be boolean")
        unresolved = event.get("unresolved_facts")
        if not isinstance(unresolved, list) or any(not isinstance(q, str) or not q.strip() for q in unresolved):
            raise ValueError(f"event {index}: unresolved_facts must be a string list")
        for field in ("supporting_context", "counter_evidence"):
            event[field] = bind(event.get(field), f"event {index} {field}")
        facts = event.get("facts")
        if not isinstance(facts, list) or any(not isinstance(f, dict) for f in facts):
            raise ValueError(f"event {index}: facts must be an array")
        keys = [f.get("name") for f in facts]
        if any(not isinstance(key, str) or key not in ALLOWED_FACTS[name] for key in keys) or len(set(keys)) != len(keys) or not required <= set(keys):
            raise ValueError(f"event {index}: supply every required fact exactly once: {sorted(required)}")
        for fact in facts:
            if fact.get("value") not in ("YES", "NO", "UNKNOWN"):
                raise ValueError(f"event {index}: fact value must be YES, NO or UNKNOWN")
            fact["citations"] = bind(fact.get("citations"), FACT_MEANINGS[fact["name"]])
            if fact["value"] != "UNKNOWN" and not fact["citations"]:
                raise ValueError(f"event {index}: {fact['name']} requires evidence")
    return row


def semantic_issues(raw, row):
    """Require an explicit independent check of each event and each asserted fact."""
    checks = raw.get("event_checks") if isinstance(raw, dict) else None
    events = row["events"]
    if not isinstance(checks, list) or len(checks) != len(events):
        return ["Semantic verification did not cover every event"]
    issues, seen = [], set()
    for check in checks:
        if not isinstance(check, dict) or type(check.get("event_index")) is not int:
            return ["Malformed semantic event check"]
        index = check["event_index"]
        if index in seen or not 0 <= index < len(events):
            return ["Duplicate or invalid semantic event index"]
        seen.add(index)
        if check.get("description_supported") is not True:
            issues.append(f"event {index}: description is not supported by the dialogue")
        required = {f["name"] for f in events[index]["facts"] if f["value"] != "UNKNOWN"}
        facts = check.get("fact_checks")
        if not isinstance(facts, list) or any(not isinstance(f, dict) for f in facts):
            return ["Malformed semantic fact checks"]
        keys = [f.get("name") for f in facts]
        if any(not isinstance(key, str) for key in keys) or len(set(keys)) != len(keys) or set(keys) != required:
            return ["Semantic verification did not cover each asserted fact exactly once"]
        for fact in facts:
            reason = fact.get("reason")
            if fact.get("assessment") != "SUPPORTED" or not isinstance(reason, str) or not reason.strip():
                issues.append(f"event {index} {fact['name']}: {reason or 'not supported'}")
    return issues
