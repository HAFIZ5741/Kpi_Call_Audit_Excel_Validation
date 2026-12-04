"""Adapters for the local Olmo-3-7B-Instruct ``POST /generate`` API."""

import json
import re
import time
from typing import Any, Dict, Optional

import requests

from app.classification.llm_client import LLMConnectionError, LLMResponseError
from app.kpi_validation.llm_client import LLMCompletionOutput, M5LLMConnectionError, M5LLMResponseError
from app.kpi_validation.schema import ProcessingMetadata


COMPACT_KPI_SYSTEM_PROMPT = """You are an HDFC Securities compliance auditor. Evaluate these three KPIs independently.

1 brokerage_reduction: violation only when RM offers brokerage reduction conditional on buying insurance/another product. Customer requests, normal tariffs, or unrelated insurance discussion are not violations.
2 unauthorized_access: violation when RM solicits/uses OTP, password, PIN/MPIN, or accesses an account without authorization. Client code, PAN, account/customer/trading ID are normal identification. Customer-entered credentials are compliant.
3 insurance_misselling: violation for hiding that a product is insurance, false lock-in/surrender/liquidity claims, or false guaranteed-return/zero-risk claims for market-linked products.

Verdicts: CONFIRMED_VIOLATION for clear proof; COMPLIANT when discussed compliantly; NOT_APPLICABLE when absent; FALSE_POSITIVE only for a refuted external allegation; INSUFFICIENT_EVIDENCE when ambiguous. Judge RM conduct independently per KPI.

Evidence must use exact segment_id, speaker_id, speaker_role, start_time, end_time and verbatim exact_quote. Never invent it. Use counter_evidence for compliant/refuting dialogue and empty arrays for absent topics. Confidence is 0..1.

Return only JSON:
{"overall_summary":"...","has_violations":false,"kpi_results":[{"kpi_name":"brokerage_reduction","verdict":"NOT_APPLICABLE","confidence":0.0,"explanation":"...","evidence":[],"counter_evidence":[],"manual_review_required":false,"review_reason":null},{"kpi_name":"unauthorized_access","verdict":"NOT_APPLICABLE","confidence":0.0,"explanation":"...","evidence":[],"counter_evidence":[],"manual_review_required":false,"review_reason":null},{"kpi_name":"insurance_misselling","verdict":"NOT_APPLICABLE","confidence":0.0,"explanation":"...","evidence":[],"counter_evidence":[],"manual_review_required":false,"review_reason":null}]}
For each evidence object use: {"segment_id":0,"speaker_id":"SPEAKER_00","speaker_role":"RM","start_time":0.0,"end_time":1.0,"exact_quote":"verbatim","evidence_explanation":"..."}."""


def _extract_json(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else cleaned[cleaned.find("{"):cleaned.rfind("}") + 1]
    if not candidate:
        raise ValueError("Olmo response did not contain a JSON object")
    return json.loads(candidate)


class OlmoGenerateAPI:
    """Minimal measured client for the server's non-OpenAI generation schema."""

    def __init__(self, base_url: str, timeout: int = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.model = "Olmo-3-7B-Instruct"
        self.last_latency_seconds = 0.0
        self.last_prompt_characters = 0
        self.last_response_characters = 0

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        if len(prompt) > 10_000:
            raise ValueError(f"Olmo prompt has {len(prompt)} characters; server limit is 10000")
        payload = {"prompt": prompt, "max_new_tokens": min(max_new_tokens, 1024)}
        started = time.perf_counter()
        try:
            response = requests.post(
                f"{self.base_url}/generate", json=payload, timeout=self.timeout
            )
        except requests.RequestException as exc:
            raise ConnectionError(f"Olmo request failed: {exc}") from exc
        self.last_latency_seconds = round(time.perf_counter() - started, 3)
        self.last_prompt_characters = len(prompt)
        if response.status_code != 200:
            raise RuntimeError(f"Olmo returned HTTP {response.status_code}: {response.text}")
        data = response.json()
        text = data.get("response", "")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"Olmo returned no generated response: {data}")
        self.model = data.get("model", self.model)
        self.last_response_characters = len(text)
        return text


class OlmoRoleClient:
    """RoleClassifier-compatible Olmo adapter."""

    def __init__(self, base_url: str, timeout: int = 300):
        self.api = OlmoGenerateAPI(base_url, timeout)
        self.model = self.api.model
        self.last_usage: Optional[Dict[str, Any]] = None

    def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 1000) -> Dict[str, Any]:
        prompt = f"INSTRUCTION:\n{system_prompt}\n\nINPUT:\n{user_prompt}\n\nJSON RESPONSE:\n"
        try:
            text = self.api.generate(prompt, max_tokens)
            self.model = self.api.model
            return _extract_json(text)
        except ConnectionError as exc:
            raise LLMConnectionError(str(exc)) from exc
        except Exception as exc:
            raise LLMResponseError(f"Olmo role response failed: {exc}") from exc


class OlmoKpiClient:
    """FullConversationKPIValidator-compatible Olmo adapter."""

    def __init__(self, base_url: str, timeout: int = 300):
        self.api = OlmoGenerateAPI(base_url, timeout)
        self.model = self.api.model
        self.prompt_variant = "compact_olmo_10k"

    def format_chatml(self, system_prompt: str, user_prompt: str) -> str:
        selected_system = system_prompt
        self.prompt_variant = "full"
        prompt = f"INSTRUCTION:\n{selected_system}\n\nINPUT:\n{user_prompt}\n\nJSON RESPONSE:\n"
        if len(prompt) > 10_000:
            selected_system = COMPACT_KPI_SYSTEM_PROMPT
            self.prompt_variant = "compact_olmo_10k"
            prompt = f"INSTRUCTION:\n{selected_system}\n\nINPUT:\n{user_prompt}\n\nJSON RESPONSE:\n"
        return prompt

    def count_tokens_preflight(self, prompt: str) -> Optional[int]:
        return None

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        check_budget: bool = True,
    ) -> LLMCompletionOutput:
        prompt = self.format_chatml(system_prompt, user_prompt)
        try:
            raw_text = self.api.generate(prompt, min(max_tokens or 1024, 1024))
            self.model = self.api.model
            parsed = _extract_json(raw_text)
        except ConnectionError as exc:
            raise M5LLMConnectionError(str(exc)) from exc
        except Exception as exc:
            raise M5LLMResponseError(f"Olmo KPI response failed: {exc}") from exc
        metadata = ProcessingMetadata(
            request_latency_seconds=self.api.last_latency_seconds,
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
            context_limit=10_000,
            token_usage_source="unavailable_character_limit_only",
            request_status="SUCCESS",
        )
        return LLMCompletionOutput(
            raw_text=raw_text,
            parsed_json=parsed,
            processing_metadata=metadata,
        )

