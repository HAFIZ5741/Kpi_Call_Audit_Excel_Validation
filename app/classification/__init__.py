"""
Speaker Role Classification and Transcript Role-Enrichment Subsystem (M4.5).
"""

from app.classification.role_schema import (
    RoleEnrichedSegment,
    RoleEnrichedTranscript,
    SpeakerRoleClassification,
)

__all__ = [
    "RoleEnrichedSegment",
    "RoleEnrichedTranscript",
    "SpeakerRoleClassification",
]
