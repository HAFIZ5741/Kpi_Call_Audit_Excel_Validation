import json
from pathlib import Path
import pytest
from app.kpi_validation.response_parser import parse_and_verify_response
from app.kpi_validation.transcript_loader import load_transcript
from app.kpi_validation.schema import KPIValidationResultItem
from tests.test_m5_evidence_binding import evaluate, turn

def test_multiple_support_counter_and_overlap(tmp_path):
 rows=[turn(11,start=0,end=5),turn(39,start=4,end=7,text="customer objects")]
 p=tmp_path/"roles.json"
 p.write_text(json.dumps(dict(recording_id="fixture",duration=10,segments=rows)))
 transcript=load_transcript(p)
 claims=[dict(segment_id=11,exact_quote="buy shares now"),dict(segment_id=39,exact_quote="customer objects")]
 raw=dict(kpi_results=[dict(kpi_name="unauthorized_trading",verdict="CONFIRMED_VIOLATION",confidence=.9,evidence=claims,counter_evidence=[claims[0]])])
 k=next(k for k in parse_and_verify_response(raw,transcript)[0] if k.kpi_name=="unauthorized_trading")
 q=k.evidence_quality
 assert q["support_count"]==2 and q["counter_evidence_count"]==1
 assert q["distinct_support_source_ids"]==[11,39]
 assert q["verified_support_count"]==2 and q["overlap_count"]==3
 assert not q["completeness_assessed"] and not q["human_reviewed"]
 assert k.manual_review_required
 assert k.evidence[0].overlapping_source_segment_ids==[39]
 assert k.evidence[0].verified_source_quote=="buy shares now"
 assert KPIValidationResultItem.model_validate_json(k.model_dump_json()).evidence_quality==q

def test_unverified_overlap_is_visible(tmp_path):
 rows=[turn(11,start=0,end=5),turn(39,start=4,end=7,text="other")]
 k,_=evaluate(tmp_path,rows,dict(segment_id=11,exact_quote="wrong quote"))
 assert k.evidence[0].verified_source_quote is None
 assert k.evidence[0].overlapping_source_segment_ids==[39]
 assert k.evidence_quality["unverified_count"]==1
 assert k.evidence[0].start_time is None and k.manual_review_required

def test_legacy_quality_unknown():
 k=KPIValidationResultItem(kpi_name="unauthorized_trading",verdict="COMPLIANT",confidence=.5,explanation="legacy")
 assert k.evidence_quality is None

def test_saved_call4_binding():
 rid="def324de-5298-410e-b6bb-231c501b4e19"
 result=next(Path("output/kpi_validation_m5/results").glob("*"+rid+"*.json"),None)
 source=next(Path("output/diarized_transcripts/ai_role_classification").glob("*"+rid+"*.json"),None)
 if result is None or source is None: pytest.skip("Optional saved Call 4 artifacts unavailable")
 before=(result.read_bytes(),source.read_bytes())
 saved=json.loads(before[0])
 raw={"kpi_results":[]}
 for k in saved["kpi_results"]:
  raw["kpi_results"].append(dict(kpi_name=k["kpi_name"],verdict=k.get("original_model_verdict") or k["verdict"],confidence=k["confidence"],explanation=k["explanation"],
    evidence=[dict(segment_id=e.get("model_segment_id",e["segment_id"]),exact_quote=e["model_generated_quote"]) for e in k["evidence"]],
    counter_evidence=[dict(segment_id=e.get("model_segment_id",e["segment_id"]),exact_quote=e["model_generated_quote"]) for e in k.get("counter_evidence",[])]))
 transcript=load_transcript(source)
 items=parse_and_verify_response(raw,transcript)[0]
 k=next(k for k in items if k.kpi_name=="unauthorized_trading")
 e29,e39=k.evidence
 assert e29.segment_id==29 and e29.quote_verification_status=="UNVERIFIED"
 assert e29.verified_source_quote is None and e29.start_time is None
 assert e39.segment_id==39 and e39.quote_verification_status=="VERIFIED_PARTIAL"
 assert 40 in e39.overlapping_source_segment_ids and e39.timing_scope=="SOURCE_TURN"
 assert k.manual_review_required and k.verdict=="CONFIRMED_VIOLATION"
 assert k.evidence_quality["unverified_count"]==1
 assert (result.read_bytes(),source.read_bytes())==before
