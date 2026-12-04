import json
import pytest
from app.kpi_validation.response_parser import verify_quote, parse_and_verify_response
from app.kpi_validation.transcript_loader import load_transcript
from app.kpi_validation.prompt_builder import SYSTEM_PROMPT, format_transcript_lines
from app.kpi_validation.kpi_rules import ACTIVE_KPI_NAMES

@pytest.mark.parametrize("quote,source", [
 ("buy shares now", "now buy shares"),
 ("buy 100 shares", "buy 1000 shares"),
 ("buy AT&T", "buy ATT"),
 ("buy XYZ", "buy ABC"),
 ("I authorized this", "I never authorized this"),
 ("the order plus extra", "the order"),
 ("sell", "resell"),
])
def test_unsupported(quote,source):
 assert verify_quote(quote,source)[0]=="UNVERIFIED"

@pytest.mark.parametrize("quote,source", [
 ("मेरा इक्विटी", "तो मेरा इक्विटी डिलीवरी"),
 ("café", "cafe\u0301"),
 ("buy  shares", "buy\tshares"),
])
def test_contiguous(quote,source):
 assert verify_quote(quote,source)[0].startswith("VERIFIED")

def evaluate(tmp_path, segments, evidence, kind="evidence"):
 p=tmp_path/"role.json"
 p.write_text(json.dumps(dict(recording_id="fixture",duration=300,segments=segments)),encoding="utf-8")
 transcript=load_transcript(p)
 items=[dict(kpi_name=k,verdict="NOT_APPLICABLE",confidence=.9) for k in ACTIVE_KPI_NAMES]
 items[0].update(verdict="CONFIRMED_VIOLATION",**{kind:[evidence]})
 result=parse_and_verify_response(dict(kpi_results=items),transcript)[0][0]
 return result,transcript

def turn(sid=32,start=97.87234,end=101.70345,text="buy shares now"):
 return dict(segment_id=sid,start=start,end=end,text=text,speaker_id="SPEAKER_00",speaker_role="RM")

@pytest.mark.parametrize("start,clock",[(97.87,"01:37.87"),(163.60,"02:43.60"),(0,"00:00.00"),(137.87,"02:17.87")])
def test_source_timing(tmp_path,start,clock):
 result,t=evaluate(tmp_path,[turn(start=start,end=start+3.12345)],dict(segment_id=32,exact_quote="buy shares now"))
 ev=result.evidence[0]
 assert ev.start_time==start and ev.end_time==start+3.12345
 assert ev.timing_scope=="SOURCE_TURN"
 assert clock in format_transcript_lines(t)
 assert "start_time" not in SYSTEM_PROMPT and "end_time" not in SYSTEM_PROMPT
 assert result.original_model_verdict=="CONFIRMED_VIOLATION"

@pytest.mark.parametrize("sid",[None,True,"32",32.5,31,43])
def test_invalid_hint(tmp_path,sid):
 result,_=evaluate(tmp_path,[turn()],dict(segment_id=sid,exact_quote="buy shares now",start_time=137.87))
 assert result.verdict=="INSUFFICIENT_EVIDENCE"
 assert result.evidence[0].model_segment_id==sid
 assert result.evidence[0].start_time is None

@pytest.mark.parametrize("segments",[
 [turn(),turn()],
 [dict(start=1,end=2,text="buy shares now")],
 [turn(start=2,end=1)],
 [turn(start=-1)],
 [dict(segment_id=32,end=5,text="buy shares now")],
])
def test_invalid_source(tmp_path,segments):
 result,_=evaluate(tmp_path,segments,dict(segment_id=32,exact_quote="buy shares now"))
 assert result.verdict=="INSUFFICIENT_EVIDENCE"
 assert result.evidence[0].start_time is None

def test_wrong_citation_offsets_and_counter(tmp_path):
 rows=[turn(31,text="different turn"),turn()]
 r,t=evaluate(tmp_path,rows,dict(segment_id=31,exact_quote="buy shares now"))
 assert r.evidence[0].segment_id==31 and r.evidence[0].start_time is None
 r,_=evaluate(tmp_path,[turn(text="  buy shares now  ")],dict(segment_id=32,exact_quote="shares"),"counter_evidence")
 ev=r.counter_evidence[0]
 assert ev.source_transcript_text[ev.source_start_offset:ev.source_end_offset]=="shares"
 assert r.verdict=="INSUFFICIENT_EVIDENCE"

def test_duplicate_quote_review(tmp_path):
 r,_=evaluate(tmp_path,[turn(),turn(45)],dict(segment_id=32,exact_quote="buy shares now"))
 assert r.manual_review_required and "another source turn" in r.review_reason

@pytest.mark.parametrize("clock",["01:37.87","01:75","garbage"])
def test_clock_is_not_source_seconds(tmp_path,clock):
 with pytest.raises(ValueError):
  evaluate(tmp_path,[turn(start=clock)],dict(segment_id=32,exact_quote="buy shares now"))

def test_advisory_resolver_cannot_change_binding(tmp_path,monkeypatch):
 import app.kpi_validation.evidence_resolver as resolver
 monkeypatch.setattr(resolver,"resolve",lambda *a: (_ for _ in ()).throw(AssertionError("canonical parser called resolver")))
 r,_=evaluate(tmp_path,[turn(31,text="different"),turn()],dict(segment_id=31,exact_quote="buy shares now"))
 assert r.evidence[0].segment_id==31 and r.verdict=="INSUFFICIENT_EVIDENCE"


def test_devanagari_sentence_boundary():
    # A Hindi sentence separator bounds an excerpt without changing its offsets.
    assert verify_quote("शेयर रखिए", "शेयर रखिए। फिर बताइए")[0] == "VERIFIED_PARTIAL"
    assert verify_quote("keep", "keep। then tell me")[0] == "VERIFIED_PARTIAL"
