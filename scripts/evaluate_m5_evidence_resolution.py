"""Replay explicitly paired M4.5 and saved M5 JSONs; no inference or discovery.

python scripts/evaluate_m5_evidence_resolution.py --pair ROLE.json M5.json --output-dir reports/shadow/run1
Repeat --pair for more recordings. The destination shadow.json must not exist.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from app.kpi_validation.evidence_resolver import Claim, POLICY_VERSION, SCHEMA_VERSION, build_index, resolve

UUID_PATTERN = re.compile(r"(?i)[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")


def read(path):
    data = path.read_bytes()
    doc = json.loads(data)
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return doc, hashlib.sha256(data).hexdigest()


def legacy_times(ev):
    # For valid IDs the saved primary interval is the cited SOURCE interval.
    # Recover model values only when explicitly labeled in the parser diagnostic.
    for flag in ev.get("evidence_integrity_flags", []):
        match = re.search(r"Timestamp mismatch on segment #\d+: model=\[([^]]+)->([^]]+)\]", flag)
        if match:
            return {"start": match[1], "end": match[2], "origin": "saved_mismatch_message"}
    return None


def evaluate(role_path, m5_path):
    transcript, digest = read(role_path)
    result, result_digest = read(m5_path)
    rid = transcript.get("recording_id")
    if not isinstance(rid, str) or not rid.strip() or rid != result.get("recording_id"):
        raise ValueError("Recording identity mismatch or missing")
    uuids = {uid.lower() for uid in UUID_PATTERN.findall(rid)}
    for path in (role_path, m5_path):
        if any(uid.lower() not in uuids for uid in UUID_PATTERN.findall(path.stem)):
            raise ValueError(f"Filename UUID contradicts recording identity: {path}")
    if result.get("transcript_sha256", digest) != digest:
        raise ValueError("Saved transcript digest contradicts selected role transcript")
    if transcript.get("source_file") != result.get("source_file"):
        raise ValueError("Source audio identity mismatch")
    for doc in (transcript, result):
        if any(uid.lower() not in rid.lower() for uid in UUID_PATTERN.findall(str(doc.get("source_file", "")))):
            raise ValueError("Audio UUID contradicts recording identity")
    duration = result.get("recording_duration_seconds")
    if duration is not None and transcript.get("duration") is not None and duration != transcript["duration"]:
        raise ValueError("Recording duration mismatch")
    if not isinstance(result.get("kpi_results"), list) or not result["kpi_results"]:
        raise ValueError("Expected nonempty saved kpi_results")
    index = build_index(rid, transcript, reference=str(role_path), sha256=digest)
    if index.issues:
        raise ValueError("Invalid role transcript: " + "; ".join(index.issues))
    by_id = {t["segment_id"]: t for t in index.turns}
    claims = []
    for kpi in result["kpi_results"]:
        if not isinstance(kpi, dict) or not isinstance(kpi.get("kpi_name"), str) or not kpi.get("verdict"):
            raise ValueError("Malformed saved KPI")
        if "evidence" not in kpi:
            raise ValueError("Saved KPI lacks its evidence list")
        for key, kind in (("evidence", "support"), ("counter_evidence", "counter_evidence")):
            evidence = kpi.get(key, [])
            if not isinstance(evidence, list):
                raise ValueError(f"Malformed {key}")
            for ordinal, ev in enumerate(evidence):
                if not isinstance(ev, dict):
                    raise ValueError("Malformed evidence item")
                flags = ev.get("evidence_integrity_flags", [])
                if not isinstance(flags, list) or any(not isinstance(flag, str) for flag in flags):
                    raise ValueError("Malformed evidence diagnostics")
                hint = ev.get("segment_id")
                turn = by_id.get(hint) if type(hint) is int else None
                snapshot = ev.get("source_transcript_text")
                if snapshot is not None and (not turn or snapshot != turn["text"].strip()):
                    raise ValueError("Cited source snapshot contradicts selected role transcript")
                if snapshot is not None:
                    for field, attr in (("start_time", "start"), ("end_time", "end"),
                                        ("speaker_id", "speaker_id"), ("speaker_role", "speaker_role")):
                        if field in ev and turn[attr] != ev[field]:
                            raise ValueError(f"Cited source {attr} differs from saved result")
                hints = {name: ev.get("model_speaker_" + name) for name in ("id", "role")}
                for flag in flags:
                    match = re.match(r"Speaker (ID|role) mismatch on segment #\d+: model=(.*?), source=", flag)
                    if match and hints[match[1].lower()] is None:
                        hints[match[1].lower()] = match[2]
                claim = Claim(rid, kpi["kpi_name"], kind, ordinal, ev.get("model_generated_quote"), hint,
                              legacy_times(ev), hints["id"], hints["role"])
                record = resolve(index, claim)
                record["saved_attribution"] = ev
                record["saved_kpi_verdict"] = kpi["verdict"]
                claims.append(record)
    return dict(recording_id=rid, transcript_reference=str(role_path), transcript_sha256=digest,
                result_reference=str(m5_path), result_sha256=result_digest,
                input_quality=result.get("input_quality"), claims=claims)


def run(pairs, output_dir):
    directory = output_dir.resolve()
    pairs = [(a.resolve(strict=True), b.resolve(strict=True)) for a, b in pairs]
    protected = {p.parent for pair in pairs for p in pair}
    protected.add((ROOT / "output").resolve())
    if any(directory.is_relative_to(p) for p in protected):
        raise ValueError("Use a separate evaluation directory outside audit and input folders")
    target = directory / "shadow.json"
    if target.exists():
        raise FileExistsError(target)
    recordings = [evaluate(a, b) for a, b in pairs]
    if len({r["recording_id"] for r in recordings}) != len(recordings):
        raise ValueError("Duplicate recording selection")
    report = dict(schema_version=SCHEMA_VERSION, policy_version=POLICY_VERSION, recordings=recordings)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="append", nargs=2, type=Path, required=True, metavar=("ROLE", "M5"))
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        print(run(args.pair, args.output_dir))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Shadow evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
