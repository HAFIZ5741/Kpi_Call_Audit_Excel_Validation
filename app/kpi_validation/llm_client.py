"""
LLM Client for M5 KPI Validation with Preflight Token Budgeting and Telemetry.

Connects to on-premises vLLM inference server hosting Qwen2.5-14B-Instruct:
- Supports preflight prompt tokenization via POST /tokenize.
- Enforces strict safety prompt budget (default 26,000 tokens out of 32,768 context).
- Formats prompts using Qwen ChatML specification.
- Captures API-reported token counts (prompt, completion, total) and wall-clock latency.
- Streams completion chunks so long generations keep the HTTP connection active.
- Calculates exact context utilization percentages against the verified 32,768 ceiling.
- Safely parses and extracts raw JSON from completions.
"""

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.kpi_validation.config import M5Config, get_m5_config
from app.kpi_validation.schema import ProcessingMetadata

logger = logging.getLogger("call_audit.kpi_validation.llm_client")


class M5LLMError(Exception):
    """Base exception for M5 LLM client errors."""
    pass


class ContextBudgetExceededError(M5LLMError):
    """Raised when prompt token count exceeds the configured safety budget."""
    pass


class M5LLMConnectionError(M5LLMError):
    """Raised when connection to LLM API fails or times out."""
    pass


class M5LLMResponseError(M5LLMError):
    """Raised when LLM API returns non-200 status or unparseable response."""
    pass


@dataclass
class LLMCompletionOutput:
    """Telemetry-enriched container for raw LLM completion responses."""

    raw_text: str
    parsed_json: Optional[Dict[str, Any]]
    processing_metadata: ProcessingMetadata


class M5QwenClient:
    """Client for on-premise Qwen vLLM completions with token telemetry."""

    def __init__(self, config: Optional[M5Config] = None):
        self.config = config or get_m5_config()
        self.base_url = self.config.llm_base_url.rstrip("/")
        self.model = self.config.llm_model
        self.timeout = self.config.llm_timeout

        self.session = requests.Session()
        retries = Retry(
            total=2,
            connect=2,
            read=False,
            status=2,
            backoff_factor=1.0,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retries)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def count_tokens_preflight(self, prompt: str) -> Optional[int]:
        """
        Count tokens of a prompt string using POST /tokenize.
        Returns token count if supported, or None if endpoint is unavailable.
        """
        url = f"{self.base_url}/tokenize"
        payload = {
            "model": self.model,
            "prompt": prompt,
        }
        try:
            resp = self.session.post(url, json=payload, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                count = data.get("count")
                if isinstance(count, int):
                    return count
            logger.warning("Tokenize endpoint returned status %d: %s", resp.status_code, resp.text)
            return None
        except Exception as e:
            logger.warning("Preflight /tokenize failed (%s). Proceeding without preflight count.", e)
            return None

    def format_chatml(self, system_prompt: str, user_prompt: str) -> str:
        """Format system and user messages into Qwen ChatML syntax."""
        if self.model == "inkling-2-mini":
            return (
                f"<|message_system|><|content_text|>{system_prompt.strip()}<|end_message|>"
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                f"<|message_user|><|content_text|>{user_prompt.strip()}<|end_message|>"
            )
        return (
            f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def extract_json_payload(self, text: str) -> Dict[str, Any]:
        """Extract and parse outermost JSON object from model output."""
        cleaned = text.strip()

        # Handle ```json ... ``` blocks
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
        if fence_match:
            candidate = fence_match.group(1).strip()
        else:
            start_idx = cleaned.find("{")
            end_idx = cleaned.rfind("}")
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                candidate = cleaned[start_idx : end_idx + 1]
            else:
                candidate = cleaned

        try:
            return json.loads(candidate)
        except json.JSONDecodeError as e:
            logger.error("Completion JSON decoding failed at position %d", e.pos)
            raise M5LLMResponseError(f"Model output is not valid JSON: {e}") from e

    def _consume_completion_stream(self, resp: requests.Response) -> Dict[str, Any]:
        """Consume an OpenAI-compatible SSE completion response.

        vLLM emits one ``data: {...}`` event per generated chunk followed by
        ``data: [DONE]``. Blank lines and comment/keepalive events are ignored.
        A non-streaming JSON fallback is retained for compatible servers that
        ignore the requested streaming mode.
        """
        text_parts = []
        finish_reason = None
        usage: Dict[str, Any] = {}
        received_event = False
        response_keys = set()
        choice_keys = set()
        delta_keys = set()
        reasoning_chars = 0
        content_events = 0
        reasoning_events = 0

        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            line = line.strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                logger.debug("Ignoring non-SSE completion line: %s", line[:120])
                continue

            payload_text = line[5:].strip()
            if payload_text == "[DONE]":
                break

            received_event = True
            try:
                event = json.loads(payload_text)
            except json.JSONDecodeError as exc:
                raise M5LLMResponseError(
                    f"Malformed JSON in streamed completion event: {exc}"
                ) from exc

            if isinstance(event.get("error"), dict):
                message = event["error"].get("message") or str(event["error"])
                raise M5LLMResponseError(f"LLM API stream returned an error: {message}")

            response_keys.update(event.keys())

            event_usage = event.get("usage")
            if isinstance(event_usage, dict) and event_usage:
                usage = event_usage

            for choice in event.get("choices") or []:
                if choice.get("index", 0) == 0:
                    choice_keys.update(choice.keys())
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    if isinstance(delta, dict):
                        delta_keys.update(delta.keys())
                        for key in ("reasoning", "reasoning_content"):
                            if isinstance(delta.get(key), str) and delta[key]:
                                reasoning_chars += len(delta[key])
                                reasoning_events += 1
                    chunk_text = delta.get("content") if self.model == "inkling-2-mini" else None
                    if chunk_text is None:
                        chunk_text = choice.get("text")
                    if isinstance(chunk_text, str):
                        text_parts.append(chunk_text)
                        if chunk_text:
                            content_events += 1

        if not received_event:
            try:
                return resp.json()
            except Exception as exc:
                raise M5LLMResponseError(
                    "LLM API returned neither SSE completion events nor a valid JSON body"
                ) from exc

        return {
            "choices": [{"text": "".join(text_parts), "finish_reason": finish_reason}],
            "usage": usage,
            "response_diagnostics": {
                "response_keys": sorted(response_keys),
                "choice_keys": sorted(choice_keys),
                "delta_keys": sorted(delta_keys),
                "content_events": content_events,
                "reasoning_events": reasoning_events,
                "reasoning_chars": reasoning_chars,
            },
        }

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        check_budget: bool = True,
        output_schema: Optional[dict] = None,
    ) -> LLMCompletionOutput:
        """
        Execute completion with preflight budgeting, latency measurement, and token extraction.
        """
        full_prompt = self.format_chatml(system_prompt, user_prompt)
        max_gen = max_tokens or self.config.max_generation_tokens

        # Preflight token budget check
        preflight_count: Optional[int] = None
        if check_budget:
            preflight_count = self.count_tokens_preflight(full_prompt)
            if preflight_count is not None:
                logger.info(
                    "Preflight token check: %d tokens (Budget: %d / %d)",
                    preflight_count,
                    self.config.max_prompt_budget,
                    self.config.context_limit,
                )
                if (preflight_count > self.config.max_prompt_budget
                        or preflight_count + max_gen > self.config.context_limit):
                    err = (
                        f"Prompt token count ({preflight_count}) exceeds configured safety budget "
                        f"({self.config.max_prompt_budget} tokens). Refusing to silently truncate transcript."
                    )
                    logger.error(err)
                    meta = ProcessingMetadata(
                        prompt_tokens=preflight_count,
                        context_limit=self.config.context_limit,
                        input_context_utilization_percent=round(
                            (preflight_count / self.config.context_limit) * 100.0, 2
                        ),
                        token_usage_source="tokenize_preflight",
                        request_status="CONTEXT_BUDGET_EXCEEDED",
                        error_message=err,
                    )
                    raise ContextBudgetExceededError(err)

        # Build payload
        inkling = self.model == "inkling-2-mini"
        payload = {
            "model": self.model,
            "max_tokens": max_gen,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if inkling:
            payload["messages"] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        else:
            payload["prompt"] = full_prompt

        if output_schema is not None:
            payload["structured_outputs"] = {"json": output_schema}
        url = f"{self.base_url}/v1/{'chat/completions' if inkling else 'completions'}"
        logger.info(
            "Dispatching M5 completion request to %s (max_tokens=%d, connect_timeout=%ds, read_timeout=%ds)",
            url, max_gen, self.config.llm_connect_timeout, self.timeout,
        )
        t_start = time.time()

        resp: Optional[requests.Response] = None
        try:
            resp = self.session.post(
                url,
                json=payload,
                timeout=(self.config.llm_connect_timeout, self.timeout),
                stream=True,
            )

            if resp.status_code != 200:
                raise M5LLMResponseError(
                    f"LLM API returned HTTP {resp.status_code}: {resp.text}"
                )

            data = self._consume_completion_stream(resp)
        except requests.exceptions.Timeout as e:
            elapsed = round(time.time() - t_start, 2)
            raise M5LLMConnectionError(
                f"KPI model request timed out after {elapsed}s "
                f"(connect limit={self.config.llm_connect_timeout}s, read limit={self.timeout}s). "
                "Check model queue/GPU load. Configure KPI_LLM_TIMEOUT for slower inference. "
                "The saved role transcript can be reused with scripts/validate_kpis_m5.py. "
                f"Details: {e}"
            ) from e
        except requests.exceptions.RequestException as e:
            raise M5LLMConnectionError(f"LLM request failed: {e}") from e
        finally:
            if resp is not None:
                resp.close()

        latency = round(time.time() - t_start, 2)

        choices = data.get("choices", [])
        if not choices:
            raise M5LLMResponseError(f"No choices returned by LLM API: {data}")

        first_choice = choices[0]
        message = first_choice.get("message") or {}
        raw_text = first_choice.get("text")
        if raw_text is None and isinstance(message, dict):
            raw_text = message.get("content")
        if raw_text is None:
            raw_text = ""
        diagnostics = data.get("response_diagnostics") or {
            "response_keys": sorted(data.keys()),
            "choice_keys": sorted(first_choice.keys()),
            "message_keys": sorted(message.keys()) if isinstance(message, dict) else [],
            "content_events": int(bool(raw_text)),
            "reasoning_events": int(bool(message.get("reasoning") or message.get("reasoning_content"))) if isinstance(message, dict) else 0,
            "reasoning_chars": sum(len(message[key]) for key in ("reasoning", "reasoning_content")
                                   if isinstance(message, dict) and isinstance(message.get(key), str)),
        }

        # Extract API usage
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", preflight_count)
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")

        if prompt_tokens is not None and completion_tokens is not None and total_tokens is None:
            total_tokens = prompt_tokens + completion_tokens

        usage_source = "api_reported" if "prompt_tokens" in usage else (
            "tokenize_preflight" if preflight_count is not None else "unavailable"
        )

        input_util = (
            round((prompt_tokens / self.config.context_limit) * 100.0, 2)
            if prompt_tokens is not None else None
        )
        total_util = (
            round((total_tokens / self.config.context_limit) * 100.0, 2)
            if total_tokens is not None else None
        )

        metadata = ProcessingMetadata(
            finish_reason=choices[0].get("finish_reason"),
            request_latency_seconds=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            context_limit=self.config.context_limit,
            input_context_utilization_percent=input_util,
            total_context_utilization_percent=total_util,
            token_usage_source=usage_source,
            request_status="SUCCESS",
            error_message=None,
        )

        logger.info(
            "Completion received in %.2fs: %s prompt tokens, %s completion tokens (Total Context Util: %s%%)",
            latency,
            prompt_tokens,
            completion_tokens,
            total_util,
        )
        details = usage.get("completion_tokens_details") or {}
        logger.info(
            "Completion response diagnostics: finish_reason=%s, content_chars=%d, "
            "reasoning_chars=%d, reasoning_tokens=%s, response_keys=%s, "
            "choice_keys=%s, delta_keys=%s, message_keys=%s, "
            "content_events=%s, reasoning_events=%s, usage_keys=%s, "
            "completion_detail_keys=%s",
            metadata.finish_reason, len(raw_text) if isinstance(raw_text, str) else 0,
            diagnostics.get("reasoning_chars", 0),
            details.get("reasoning_tokens") if isinstance(details, dict) else None,
            diagnostics.get("response_keys"), diagnostics.get("choice_keys"),
            diagnostics.get("delta_keys", []), diagnostics.get("message_keys", []),
            diagnostics.get("content_events", 0), diagnostics.get("reasoning_events", 0),
            sorted(usage.keys()), sorted(details.keys()) if isinstance(details, dict) else [],
        )

        parsed_json: Optional[Dict[str, Any]] = None
        try:
            parsed_json = self.extract_json_payload(raw_text)
            metadata.completion_parse_status = "SUCCESS"
        except Exception as exc:
            metadata.completion_parse_status = "FAILED"
            cause = exc.__cause__ if isinstance(exc, M5LLMResponseError) else exc
            if isinstance(raw_text, str) and not raw_text.strip():
                if metadata.finish_reason == "length":
                    metadata.completion_parse_error_code = "OUTPUT_TOKEN_LIMIT_WITHOUT_CONTENT"
                    metadata.completion_parse_error_message = "Output token limit reached before final content was produced."
                else:
                    metadata.completion_parse_error_code = "EMPTY_COMPLETION"
                    metadata.completion_parse_error_message = "Completion is empty."
            elif isinstance(cause, json.JSONDecodeError):
                metadata.completion_parse_error_code = "INVALID_JSON"
                metadata.completion_parse_error_message = "Completion contains invalid JSON syntax."
                metadata.completion_parse_error_position = cause.pos
            else:
                metadata.completion_parse_error_code = "UNEXPECTED_EXTRACTION_ERROR"
                metadata.completion_parse_error_message = "Completion extraction failed unexpectedly."
            logger.warning("Completion parsing failed (%s)", metadata.completion_parse_error_code)

        return LLMCompletionOutput(
            raw_text=raw_text,
            parsed_json=parsed_json,
            processing_metadata=metadata,
        )
