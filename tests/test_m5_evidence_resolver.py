"""Synthetic offline tests; no model, audit worker, or real recordings."""
import copy
import json
from uuid import uuid4

import pytest

from app.kpi_validation.evidence_resolver import Claim, build_index, resolve
from scripts.evaluate_m5_evidence_resolution import main, run


def transcript(*texts, rid="sample"):
    return {"recording_id": rid, "duration": 100, "source_file": rid + ".wav", "segments": [
        dict(segment_id=i, text=text, start=2*i, end=2*i+1, speaker_id=f"s{i}", speaker_role="RM")
        for i, text in enumerate(texts)
    ]}


def locate(doc, quote, hint=None, **kwargs):
    idx = build_index(doc["recording_id"], doc, reference="test", sha256="test")
    return resolve(idx, Claim(doc["recording_id"], "trading", "support", 0, quote, hint, **kwargs))


def test_unique_exact_and_excerpt():
    text = "I did not authorize the order."
    doc = transcript(text)
    saved = copy.deepcopy(doc)
    for quote, method in [(text, "EXACT_FULL_TURN"), ("not authorize the order", "EXACT_EXCERPT")]:
        result = locate(doc, quote)
        c, = result["candidates"]
        s, = c["spans"]
        assert result["resolved_segment_ids"] == [0]
        assert c["method"] == method
        assert text[s["start_offset"]:s["end_offset"]] == quote
        assert s["start_seconds"] == 0 and s["end_seconds"] == 1
        assert "verdict" not in result
    assert doc == saved


@pytest.mark.parametrize("texts,quote,ids", [
    (["please hold please hold"], "please hold", [0, 0]),
    (["hold the shares", "please hold the shares now"], "hold the shares", [0, 1]),
    (["हाँ", "हाँ"], "हाँ", [0, 1]),
])
def test_all_occurrences(texts, quote, ids):
    r = locate(transcript(*texts), quote, ids[-1])
    assert r["resolution_status"] == "AMBIGUOUS"
    assert [c["spans"][0]["segment_id"] for c in r["candidates"]] == ids
    assert not r["resolved_segment_ids"]
    if len(texts) > 1:
        assert "CROSS_SPEAKER" in r["review_reasons"]


def test_nfc_and_whitespace_retain_original_offsets():
    raw = "please  hold\tCafe\u0301 शेयर"
    c, = locate(transcript(raw), "hold Café शेयर")["candidates"]
    assert c["method"] == "NORMALIZED"
    s, = c["spans"]
    assert raw[s["start_offset"]:s["end_offset"]] == s["source_quote"] == raw[8:]


@pytest.mark.parametrize("source,altered", [
    ("pay INR -1,500.50", "pay INR 1,500.50"), ("pay INR 1,500.50", "pay INR 1,500"),
    ("buy ABC-01 now", "buy ABC now"), ("do not sell", "do sell"),
    ("राशि दस है", "रशि दस है"), ("क़दम देख लो", "कदम देख लो"),
    ("जी अभी hold करो", "जी अभी HOLD करो"), ("hold these shares!", "hold these shares?"),
    ("hold these shares", "hold those shares"),
])
def test_no_semantic_fuzzy_or_punctuation_repair(source, altered):
    r = locate(transcript(source), altered)
    assert r["resolution_status"] == "NO_MATCH" and not r["resolved_segment_ids"]


@pytest.mark.parametrize("generic", ["हाँ", "जी", "ठीक है", "हम्म", "हाँ जी हाँ"])
def test_generic(generic):
    assert "LOW_SPECIFICITY" in locate(transcript(generic), generic)["review_reasons"]


@pytest.mark.parametrize("hint", [0, -1, True, "1", 99])
def test_hint_cannot_move_source(hint):
    r = locate(transcript("some unrelated words", "hold this position"), "hold this position", hint)
    assert r["resolution_status"] == "CONFLICTING_HINT"
    assert r["claim"]["segment_hint"] == hint and not r["resolved_segment_ids"]
    assert r["candidates"][0]["spans"][0]["segment_id"] == 1


@pytest.mark.parametrize("overlap", [False, True])
def test_multi_turn_intervals(overlap):
    doc = transcript("first please hold", "this position today")
    doc["segments"][1]["speaker_role"] = "CUSTOMER"
    if overlap:
        doc["segments"][0]["end"] = 2.5
    r = locate(doc, "please hold this position")
    c, = r["candidates"]
    assert c["method"] == "MULTI_TURN"
    a, b = c["spans"]
    assert (a["source_quote"], b["source_quote"]) == ("please hold", "this position")
    assert a["speaker_id"] != b["speaker_id"] and a["role"] != b["role"]
    assert (a["end_seconds"] > b["start_seconds"]) == overlap
    assert bool(a["overlap_ids"]) == overlap and not r["resolved_segment_ids"]


@pytest.mark.parametrize("patch", [
    {"segment_id": None}, {"segment_id": -1}, {"segment_id": True}, {"segment_id": 0},
    {"start": -1}, {"start": "2"}, {"start": float("nan")}, {"end": float("inf")},
    {"end": 101}, {"end": 0}, {"text": ""}, {"text": None}, {"speaker_role": "invalid"},
    {"speaker_id": ""}, {"overlap_with_segments": [999]},
])
def test_bad_source_cannot_establish_uniqueness(patch):
    doc = transcript("hold the shares", "other words here")
    doc["segments"][1].update(patch)
    r = locate(doc, "hold the shares")
    assert not r["search_complete"] and r["source_issues"]
    assert r["resolution_status"] == "INCOMPLETE_SEARCH" and not r["resolved_segment_ids"]


def test_missing_id_and_role():
    doc = transcript("hold the shares")
    del doc["segments"][0]["segment_id"], doc["segments"][0]["speaker_role"]
    assert len(locate(doc, "hold the shares")["source_issues"]) == 2


def test_unknown_role_speaker_hint_and_diagnostic_time():
    doc = transcript("hold the shares")
    doc["segments"][0]["speaker_role"] = "UNKNOWN"
    r = locate(doc, "hold the shares", role_hint="RM", legacy_times={"start": "40", "end": "bad"})
    assert {"UNKNOWN_ATTRIBUTION", "SPEAKER_HINT_DISAGREES"} <= set(r["review_reasons"])
    assert r["candidates"][0]["spans"][0]["legacy_minus_source_seconds"] == {"start": 40}
    assert not r["resolved_segment_ids"]


def test_repeated_call_label_does_not_join_recordings(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    pairs = [pair(first), pair(second)]
    report = json.loads(run(pairs, tmp_path / "out").read_bytes())
    recordings = report["recordings"]
    assert len({r["recording_id"] for r in recordings}) == 2
    assert len({r["transcript_sha256"] for r in recordings}) == 2
    with pytest.raises(ValueError, match="identity"):
        run([(pairs[0][0], pairs[1][1])], tmp_path / "mixed")


def test_temporal_and_speaker_diagnostics_are_not_source_fields(tmp_path):
    role, saved = pair(tmp_path)
    obj = json.loads(saved.read_bytes())
    obj["kpi_results"][0]["evidence"][0]["evidence_integrity_flags"] = [
        "Timestamp mismatch on segment #0: model=[40.1->41.1], source=[0->1].",
        "Speaker role mismatch on segment #0: model=CUSTOMER, source=RM.",
    ]
    saved.write_text(json.dumps(obj), encoding="utf-8")
    result = json.loads(run([(role, saved)], tmp_path / "out").read_bytes())
    claim = result["recordings"][0]["claims"][0]
    span = claim["candidates"][0]["spans"][0]
    assert claim["claim"]["role_hint"] == "CUSTOMER" and span["role"] == "RM"
    assert span["legacy_minus_source_seconds"] == {"start": 40.1, "end": 40.1}
    assert "SPEAKER_HINT_DISAGREES" in claim["review_reasons"]


def pair(tmp_path):
    rid = str(uuid4())
    doc = transcript("hold the shares", rid=rid)
    evidence = dict(segment_id=0, model_generated_quote="hold the shares", exact_quote="fallback",
                    source_transcript_text="hold the shares", start_time=0, end_time=1)
    result = dict(recording_id=rid, source_file=doc["source_file"], recording_duration_seconds=100,
                  kpi_results=[dict(kpi_name="trading", verdict="INSUFFICIENT_EVIDENCE", evidence=[evidence],
                                    counter_evidence=[dict(segment_id=0, exact_quote="hold the shares")])])
    paths = []
    for name, obj in [("role", doc), ("result", result)]:
        p = tmp_path / name / (rid + ".json")
        p.parent.mkdir()
        p.write_text(json.dumps(obj), encoding="utf-8")
        paths.append(p)
    return tuple(paths)


def test_cli_replay_preservation(tmp_path):
    paths = pair(tmp_path)
    before = [p.read_bytes() for p in paths]
    target = tmp_path / "one"
    main(["--pair", *map(str, paths), "--output-dir", str(target)])
    output = (target / "shadow.json").read_bytes()
    assert run([paths], tmp_path / "two").read_bytes() == output
    a, b = json.loads(output)["recordings"][0]["claims"]
    assert a["claim"]["kind"] == "support" and b["claim"]["kind"] == "counter_evidence"
    assert b["resolution_status"] == "INVALID_CLAIM" and b["claim"]["quote"] is None
    with pytest.raises(FileExistsError):
        run([paths], target)
    with pytest.raises(ValueError, match="separate"):
        run([paths], paths[0].parent / "unsafe")
    assert before == [p.read_bytes() for p in paths]
    assert (target / "shadow.json").read_bytes() == output


@pytest.mark.parametrize("fault", ["uuid", "filename", "duration", "snapshot", "missing", "schema", "id", "role"])
def test_cli_rejects_invalid_pair(tmp_path, fault):
    role, m5 = pair(tmp_path)
    path = role if fault in {"id", "role"} else m5
    obj = json.loads(path.read_bytes())
    if fault == "uuid":
        obj["recording_id"] = str(uuid4())
    elif fault == "filename":
        m5 = m5.rename(m5.with_name(str(uuid4()) + ".json"))
    elif fault == "duration":
        obj["recording_duration_seconds"] = 99
    elif fault == "snapshot":
        obj["kpi_results"][0]["evidence"][0]["source_transcript_text"] = "wrong revision"
    elif fault == "missing":
        m5 = tmp_path / "missing.json"
    elif fault == "schema":
        obj["kpi_results"] = {}
    elif fault == "role":
        del obj["segments"][0]["speaker_role"]
    else:
        del obj["segments"][0]["segment_id"]
    if fault not in {"filename", "missing"}:
        path.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises((OSError, ValueError)):
        run([(role, m5)], tmp_path / "out")
    assert not (tmp_path / "out").exists()
