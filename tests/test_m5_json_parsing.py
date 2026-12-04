import json
import logging
from copy import deepcopy
from unittest.mock import Mock
import pytest
from app.kpi_validation.llm_client import M5QwenClient
from app.kpi_validation.config import M5Config
from app.kpi_validation.schema import ProcessingMetadata
from app.kpi_validation.prompt_builder import format_transcript_lines, SYSTEM_PROMPT
from app.kpi_validation.transcript_loader import StandardizedTranscript, StandardizedTurn
from app.kpi_validation.response_parser import parse_and_verify_response
from app.kpi_validation.kpi_rules import ACTIVE_KPI_NAMES

def client_for(text):
 client=M5QwenClient(M5Config())
 response=Mock(status_code=200)
 response.json.return_value={"choices":[{"text":text}],"usage":{"prompt_tokens":10,"completion_tokens":20}}
 response.iter_lines.return_value=[]
 client.session=Mock()
 client.session.post.return_value=response
 return client

@pytest.mark.parametrize("literal",["011","039"])
def test_invalid_numbers(literal):
 text='{"kpi_results":[{"segment_id":'+literal+'}]}'
 client=client_for(text)
 out=client.complete("system","user",check_budget=False)
 assert out.raw_text==text and out.parsed_json is None
 meta=out.processing_metadata
 assert meta.request_status=="SUCCESS"
 assert meta.completion_parse_status=="FAILED"
 assert meta.completion_parse_error_code=="INVALID_JSON"
 assert meta.completion_parse_error_position is not None
 assert literal not in meta.completion_parse_error_message
 client.session.post.assert_called_once()
 transcript=StandardizedTranscript("fixture","fixture.wav",5,1,{"SPEAKER_00":"RM"},[],None)
 items=parse_and_verify_response(out.parsed_json,transcript)[0]
 assert {i.kpi_name for i in items}==set(ACTIVE_KPI_NAMES)
 assert all(i.verdict=="INSUFFICIENT_EVIDENCE" and i.confidence==0 and i.manual_review_required
            and not i.evidence and not i.counter_evidence for i in items)

@pytest.mark.parametrize("text,code",[("","EMPTY_COMPLETION"),("  \n","EMPTY_COMPLETION"),('{"oops":}',"INVALID_JSON")])
def test_failure_classification(text,code):
 out=client_for(text).complete("system","user",check_budget=False)
 assert out.processing_metadata.completion_parse_error_code==code
 assert out.processing_metadata.request_status=="SUCCESS"


def test_reasoning_only_stream_reports_token_limit_without_logging_reasoning(caplog):
 client=M5QwenClient(M5Config(llm_model="inkling-2-mini"))
 response=Mock(status_code=200)
 events=[
  {"choices":[{"index":0,"delta":{"reasoning":"private reasoning"},"finish_reason":None}]},
  {"choices":[{"index":0,"delta":{"content":None},"finish_reason":"length"}]},
  {"choices":[],"usage":{"prompt_tokens":25,"completion_tokens":16,"total_tokens":41,
                       "completion_tokens_details":{"reasoning_tokens":14}}},
 ]
 response.iter_lines.return_value=[*(f"data: {json.dumps(event)}".encode() for event in events), b"data: [DONE]"]
 client.session=Mock()
 client.session.post.return_value=response
 with caplog.at_level(logging.INFO, logger="call_audit.kpi_validation.llm_client"):
  out=client.complete("system","user",max_tokens=16,check_budget=False)
 assert out.raw_text=="" and out.parsed_json is None
 meta=out.processing_metadata
 assert meta.finish_reason=="length"
 assert meta.completion_parse_error_code=="OUTPUT_TOKEN_LIMIT_WITHOUT_CONTENT"
 assert "reasoning_tokens=14" in caplog.text
 assert "reasoning_chars=17" in caplog.text
 assert "private reasoning" not in caplog.text
 assert client.session.post.call_args.kwargs["json"]["max_tokens"]==16


def test_nonstream_reasoning_only_response_reports_token_limit():
 client=client_for("")
 client.session.post.return_value.json.return_value={
  "choices":[{"message":{"content":None,"reasoning":"private reasoning"},"finish_reason":"length"}],
  "usage":{"prompt_tokens":25,"completion_tokens":16,
           "completion_tokens_details":{"reasoning_tokens":14}},
 }
 out=client.complete("system","user",check_budget=False)
 assert out.raw_text==""
 assert out.processing_metadata.completion_parse_error_code=="OUTPUT_TOKEN_LIMIT_WITHOUT_CONTENT"


def test_nonstream_chat_content_is_parsed():
 client=client_for("")
 client.session.post.return_value.json.return_value={
  "choices":[{"message":{"content":"{\"ok\": true}","reasoning":"private reasoning"},
              "finish_reason":"stop"}],
  "usage":{"prompt_tokens":25,"completion_tokens":20},
 }
 out=client.complete("system","user",check_budget=False)
 assert out.parsed_json=={"ok":True}
 assert out.processing_metadata.completion_parse_status=="SUCCESS"

def test_unexpected(monkeypatch):
 client=client_for('{"valid":true}')
 def fail(text): raise RuntimeError("private customer secret")
 monkeypatch.setattr(client,"extract_json_payload",fail)
 meta=client.complete("system","user",check_budget=False).processing_metadata
 assert meta.completion_parse_error_code=="UNEXPECTED_EXTRACTION_ERROR"
 assert "secret" not in meta.model_dump_json()

def test_valid():
 text=json.dumps({"ids":[1,7,11,39]})
 out=client_for(text).complete("system","user",check_budget=False)
 assert out.parsed_json=={"ids":[1,7,11,39]}
 meta=out.processing_metadata
 assert meta.completion_parse_status=="SUCCESS"
 assert meta.completion_parse_error_code is None
 assert ProcessingMetadata.model_validate_json(meta.model_dump_json())==meta
 assert ProcessingMetadata.model_validate({"request_status":"SUCCESS"}).completion_parse_status is None

def test_prompt_identity():
 turns=[StandardizedTurn(i,"SPEAKER_00","RM",1,2,1,"same text") for i in [1,7,11,39]]
 transcript=StandardizedTranscript("fixture","fixture.wav",5,1,{"SPEAKER_00":"RM"},turns,None)
 before=deepcopy(transcript)
 prompt=format_transcript_lines(transcript)
 for i in [1,7,11,39]:
  assert f"Seg #{i} " in prompt
  assert f"Seg #{i:03d} " not in prompt
 assert transcript==before
 assert "unpadded JSON integers" in SYSTEM_PROMPT
 assert "start_time" not in SYSTEM_PROMPT
