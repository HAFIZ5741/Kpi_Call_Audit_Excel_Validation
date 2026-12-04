"""
Configuration Settings for M5 KPI Compliance Validation.

Defines isolated configuration parameters for Approach 1 (Full Conversation):
- On-premise Qwen vLLM endpoint and model defaults.
- Verified context window limit (32,768 tokens).
- Experimental prompt safety budget (26,000 tokens) reserving output & safety headroom.
- Output directories for KPI validation results and logs.
"""

from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field

from app.core.config import get_settings


class M5Config(BaseModel):
    """Configuration for M5 KPI validation module."""

    # LLM Service Settings
    llm_base_url: str = Field(
        default_factory=lambda: get_settings().LLM_API_BASE_URL,
        description="On-premises vLLM Qwen server base URL",
    )
    llm_model: str = Field(
        default_factory=lambda: get_settings().LLM_MODEL,
        description="Model identifier served by vLLM",
    )
    llm_timeout: int = Field(
        default_factory=lambda: get_settings().KPI_LLM_TIMEOUT,
        gt=0,
        description="KPI completion read timeout in seconds",
    )
    llm_connect_timeout: int = Field(default=10, gt=0, description="Connection timeout in seconds")

    # Token and Context Window Budgets (Verified on Qwen 2.5 14B)
    context_limit: int = Field(
        default=40000,
        description="Verified maximum context length supported by running model",
    )
    max_prompt_budget: int = Field(
        default=26000,
        description="Maximum allowed prompt tokens before failing with context budget error",
    )
    max_generation_tokens: int = Field(
        default=6000,
        description="Maximum tokens allocated for KPI structured output generation",
    )
    temperature: float = Field(
        default=0.0,
        description="Deterministic sampling temperature",
    )
    top_p: float = Field(
        default=0.95,
        description="Top-p sampling parameter",
    )

    # Output Paths
    results_dir: Path = Field(
        default_factory=lambda: Path("output/kpi_validation_m5/results"),
        description="Directory for M5 validation result JSON files",
    )
    logs_dir: Path = Field(
        default_factory=lambda: Path("output/kpi_validation_m5/logs"),
        description="Directory for M5 execution logs",
    )

    prompt_version: str = Field(
        default="6.0.0",
        description="Semantic version of M5 Full Conversation prompt (H1: 5-state verdicts, evidence verification)",
    )
    validation_approach: str = Field(
        default="approach_1_full_conversation",
        description="Validation methodology identifier",
    )

    def ensure_directories(self) -> None:
        """Create output directories if they do not exist."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


_default_config: Optional[M5Config] = None


def get_m5_config() -> M5Config:
    """Retrieve or initialize default M5 configuration."""
    global _default_config
    if _default_config is None:
        _default_config = M5Config()
        _default_config.ensure_directories()
    return _default_config
