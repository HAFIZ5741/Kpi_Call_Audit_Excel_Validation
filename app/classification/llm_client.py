"""
Remote LLM API Client for M4.5 Role Classification.

Connects to the on-premises vLLM inference server hosting Qwen2.5-14B-Instruct
via `POST /v1/completions` using ChatML-formatted completion prompts.

Features:
- Deterministic decoding (temperature=0.0, top_p=0.95)
- ChatML formatting: `<|im_start|>system...<|im_end|>\n<|im_start|>user...<|im_end|>\n<|im_start|>assistant\n`
- Exponential backoff retry ONLY for transient network/server errors (timeouts, 429, 5xx)
- Fail-fast on client errors (400, 422)
- Robust JSON payload extraction and parsing (strips markdown code blocks)
- Health check validation
"""

import json
import logging
import re
import time
from typing import Any, Dict, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.core.config import Settings, get_settings

logger = logging.getLogger("call_audit.classification.llm_client")


class LLMClientError(Exception):
    """Base exception for LLM API client errors."""
    pass


class LLMConnectionError(LLMClientError):
    """Raised when connection to LLM API fails."""
    pass


class LLMResponseError(LLMClientError):
    """Raised when LLM API returns an error or malformed payload."""
    pass


class QwenLLMClient:
    """
    Client for interacting with on-premises Qwen 2.5 14B vLLM Completion endpoint.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
        settings: Optional[Settings] = None,
    ):
        cfg = settings or get_settings()
        self.base_url = (base_url or cfg.LLM_API_BASE_URL).rstrip("/")
        self.model = model or cfg.LLM_MODEL
        self.timeout = timeout if timeout is not None else cfg.LLM_TIMEOUT

        self.session = requests.Session()
        self.last_usage: Optional[Dict[str, Any]] = None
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

    def health_check(self) -> bool:
        """
        Verify the LLM server is reachable and reports healthy.
        """
        url = f"{self.base_url}/health"
        try:
            resp = self.session.get(url, timeout=5)
            if resp.status_code == 200:
                logger.info("LLM API health check succeeded at %s", url)
                return True
            logger.warning("LLM API health check failed with status %d: %s", resp.status_code, resp.text)
            return False
        except Exception as e:
            logger.warning("LLM API health check unreachable at %s: %s", url, e)
            return False

    def check_model_available(self) -> bool:
        """
        Verify that the requested model is served by the vLLM server.
        """
        url = f"{self.base_url}/v1/models"
        try:
            resp = self.session.get(url, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("id") for m in data.get("data", [])]
                if self.model in models:
                    logger.info("Model '%s' is available on LLM server", self.model)
                    return True
                logger.warning("Model '%s' not found in available models: %s", self.model, models)
                return False
            return False
        except Exception as e:
            logger.warning("Failed to query models from %s: %s", url, e)
            return False

    def format_chatml_prompt(self, system_prompt: str, user_prompt: str) -> str:
        """
        Construct a ChatML format prompt compatible with Qwen 2.5 Instruct models.
        """
        if self.model == "inkling-2-mini":
            return (
                f"<|message_system|><|content_text|>{system_prompt.strip()}<|end_message|>"
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                f"<|message_user|><|content_text|>{user_prompt.strip()}<|end_message|>"
            )
        prompt = (
            f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return prompt

    def generate_completion(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> str:
        """
        Call POST /v1/completions with deterministic sampling.
        """
        inkling = self.model == "inkling-2-mini"
        url = f"{self.base_url}/v1/{'chat/completions' if inkling else 'completions'}"
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
        }
        if inkling:
            match = re.fullmatch(
                r"<\|message_system\|><\|content_text\|>(.*?)<\|end_message\|>"
                r"<\|message_system\|><\|content_text\|>Thinking effort level: 0\.9<\|end_message\|>"
                r"<\|message_user\|><\|content_text\|>(.*?)<\|end_message\|>",
                prompt, re.DOTALL,
            )
            payload["messages"] = [
                {"role": "system", "content": match.group(1) if match else prompt},
                {"role": "user", "content": match.group(2) if match else ""},
            ]
        else:
            payload["prompt"] = prompt

        logger.debug("Sending completion request to %s (max_tokens=%d)", url, max_tokens)
        start_time = time.time()

        try:
            resp = self.session.post(url, json=payload, timeout=self.timeout)
        except requests.exceptions.Timeout as e:
            raise LLMConnectionError(f"LLM API request timed out after {self.timeout}s: {e}") from e
        except requests.exceptions.RequestException as e:
            raise LLMConnectionError(f"LLM API request failed: {e}") from e

        elapsed = time.time() - start_time

        if resp.status_code != 200:
            error_msg = f"LLM API returned HTTP {resp.status_code}: {resp.text}"
            logger.error(error_msg)
            raise LLMResponseError(error_msg)

        try:
            data = resp.json()
        except ValueError as e:
            raise LLMResponseError(f"Malformed JSON in LLM API response: {resp.text}") from e

        choices = data.get("choices", [])
        if not choices:
            raise LLMResponseError(f"No choices returned by LLM API: {data}")

        completion_text = choices[0].get("message", {}).get("content", "") if inkling else choices[0].get("text", "")
        usage = data.get("usage", {})
        self.last_usage = usage
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")

        logger.info(
            "Received completion in %.2fs (%d characters, prompt_tokens=%s, completion_tokens=%s)",
            elapsed,
            len(completion_text),
            prompt_tokens,
            completion_tokens,
        )
        return completion_text

    def extract_json_payload(self, text: str) -> Dict[str, Any]:
        """
        Safely extract and parse JSON payload from LLM text output.
        Handles optional markdown code fences (```json ... ```).
        """
        cleaned = text.strip()

        # Handle ```json ... ``` or ``` ... ```
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
        if fence_match:
            candidate = fence_match.group(1).strip()
        else:
            # Look for outermost { ... }
            start_idx = cleaned.find("{")
            end_idx = cleaned.rfind("}")
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                candidate = cleaned[start_idx : end_idx + 1]
            else:
                candidate = cleaned

        try:
            return json.loads(candidate)
        except json.JSONDecodeError as e:
            logger.error("JSON decode error on LLM output candidate: %s\nRaw output: %s", e, cleaned)
            raise LLMResponseError(f"Failed to parse JSON from LLM output: {e}") from e

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1000,
    ) -> Dict[str, Any]:
        """
        End-to-end ChatML prompt formatting, deterministic completion call, and JSON parsing.
        """
        full_prompt = self.format_chatml_prompt(system_prompt, user_prompt)
        text_resp = self.generate_completion(full_prompt, max_tokens=max_tokens)
        return self.extract_json_payload(text_resp)
