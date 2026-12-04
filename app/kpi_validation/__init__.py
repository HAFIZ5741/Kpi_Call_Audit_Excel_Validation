"""
M5 KPI Compliance Validation Package (Approach 1: Full Conversation).

Phase H1 & H2 – 5-state verdict taxonomy, evidence integrity, and quality gate.
"""

from app.kpi_validation.config import M5Config, get_m5_config
from app.kpi_validation.quality_gate import QualityGate, QualityGateResult
from app.kpi_validation.schema import (
    EvidenceVerificationStatus,
    KPIEvidenceItem,
    KPIValidationResultItem,
    KPIVerdictType,
    M5ValidationResult,
    ProcessingMetadata,
    TranscriptQualitySummary,
)
from app.kpi_validation.transcript_loader import (
    StandardizedTranscript,
    StandardizedTurn,
    load_transcript,
)
from app.kpi_validation.validator import (
    FullConversationKPIValidator,
    M5ValidatorError,
    OutputCollisionError,
)

__all__ = [
    "M5Config",
    "get_m5_config",
    "M5ValidationResult",
    "KPIValidationResultItem",
    "KPIEvidenceItem",
    "KPIVerdictType",
    "EvidenceVerificationStatus",
    "ProcessingMetadata",
    "TranscriptQualitySummary",
    "StandardizedTranscript",
    "StandardizedTurn",
    "load_transcript",
    "FullConversationKPIValidator",
    "QualityGate",
    "QualityGateResult",
    "M5ValidatorError",
    "OutputCollisionError",
]
