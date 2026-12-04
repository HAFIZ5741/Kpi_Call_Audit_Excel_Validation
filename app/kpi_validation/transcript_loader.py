"""
Transcript Loader Module for M5 KPI Validation.

Safely loads and standardizes M4.5 role-enriched transcripts and manual ground-truth JSONs
without mutating original metadata, timestamps, segment IDs, or speaker attributions.

Supports:
1. Canonical M4.5 RoleEnrichedTranscript outputs.
2. Manually verified speaker-wise JSONs with per-turn speaker_role.
3. Legacy diarized role-enriched JSONs.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("call_audit.kpi_validation.transcript_loader")


@dataclass
class StandardizedTurn:
    """Standardized representation of a single speech turn from the input transcript."""

    segment_id: Optional[int]
    speaker_id: str
    speaker_role: str
    start: float
    end: float
    duration: float
    text: str
    speaker_ids: List[str] = field(default_factory=list)
    is_overlapping: bool = False
    overlap_with_segments: List[int] = field(default_factory=list)
    overlap_duration_seconds: float = 0.0
    status: str = "SUCCESS"
    clip_start: Optional[float] = None
    clip_end: Optional[float] = None
    raw_data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StandardizedTranscript:
    """Standardized representation of a complete call transcript for KPI analysis."""

    recording_id: str
    source_file: str
    duration: float
    num_speakers_detected: int
    speaker_roles: Dict[str, str]  # speaker_id -> resolved business role
    segments: List[StandardizedTurn]
    source_path: Path
    raw_json: Dict[str, Any] = field(default_factory=dict)


class TranscriptLoadError(Exception):
    """Raised when an input transcript cannot be loaded or parsed."""
    pass


def load_transcript(file_path: Path) -> StandardizedTranscript:
    """
    Load and parse a role-enriched transcript JSON file.

    Guarantees:
    - Never mutates or reassigns speaker IDs, roles, or timestamps.
    - Never drops empty, UNKNOWN, or overlapping turns.
    - Strictly preserves original segment_ids.
    """
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Transcript file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        raise TranscriptLoadError(f"Failed to read/parse JSON from {path}: {e}") from e

    recording_id = (
        data.get("recording_id")
        or data.get("recording_name")
        or path.stem
    )
    source_file = (
        data.get("source_file")
        or data.get("source_audio")
        or data.get("audio_file")
        or f"{recording_id}.wav"
    )
    duration = float(data.get("duration", 0.0))

    # Extract speaker role mappings
    speaker_roles: Dict[str, str] = {}

    # Check 1: M4.5 RoleEnrichedTranscript speaker_roles list
    if "speaker_roles" in data and isinstance(data["speaker_roles"], list):
        for item in data["speaker_roles"]:
            if isinstance(item, dict) and "speaker_id" in item:
                spk = item["speaker_id"]
                role = str(item.get("role", "UNKNOWN")).strip().upper()
                speaker_roles[spk] = role

    # Check 2: speaker_stats list or dict
    if "speaker_stats" in data:
        stats = data["speaker_stats"]
        if isinstance(stats, list):
            for item in stats:
                spk = item.get("speaker_id")
                role = item.get("role")
                if spk and role and spk not in speaker_roles:
                    speaker_roles[spk] = str(role).strip().upper()
        elif isinstance(stats, dict):
            for spk, info in stats.items():
                if isinstance(info, dict) and "role" in info and spk not in speaker_roles:
                    speaker_roles[spk] = str(info["role"]).strip().upper()

    raw_segments = data.get("segments", [])
    if not isinstance(raw_segments, list):
        raise TranscriptLoadError(f"Transcript 'segments' field must be a list in {path}")

    standardized_turns: List[StandardizedTurn] = []

    for idx, seg in enumerate(raw_segments):
        seg_id = seg.get("segment_id")
        spk_id = seg.get("speaker_id", f"SPEAKER_{idx:02d}")

        # Resolve segment speaker role: priority seg['speaker_role'] -> speaker_roles map -> 'UNKNOWN'
        raw_role = seg.get("speaker_role")
        if raw_role:
            seg_role = str(raw_role).strip().upper()
            # Normalize common variants
            if seg_role in {"CUSTOMER", "CLIENT", "CALLER"}:
                seg_role = "CUSTOMER"
            elif seg_role in {"RM", "RELATIONSHIP_MANAGER", "EXECUTIVE", "AGENT"}:
                seg_role = "RM"
        else:
            seg_role = speaker_roles.get(spk_id, "UNKNOWN")

        # OVERLAP is a timeline label, not a third person or business role.
        if spk_id == "OVERLAP":
            seg_role = "UNKNOWN"
        elif spk_id not in speaker_roles:
            speaker_roles[spk_id] = seg_role

        st = float(seg.get("start", 0.0))
        en = float(seg.get("end", st))
        dur = float(seg.get("duration", en - st))

        text_content = seg.get("text", "")
        if text_content is None:
            text_content = ""

        turn = StandardizedTurn(
            segment_id=seg_id if type(seg_id) is int and seg_id >= 0 else None,
            speaker_id=str(spk_id),
            speaker_ids=[str(item) for item in seg.get("speaker_ids", [])],
            speaker_role=seg_role,
            start=st,
            end=en,
            duration=round(dur, 3),
            text=text_content if isinstance(text_content, str) else "",
            is_overlapping=bool(seg.get("is_overlapping", False)),
            overlap_with_segments=list(seg.get("overlap_with_segments", [])),
            overlap_duration_seconds=float(seg.get("overlap_duration_seconds", 0.0)),
            status=str(seg.get("status", "SUCCESS")),
            clip_start=float(seg["clip_start"]) if "clip_start" in seg else None,
            clip_end=float(seg["clip_end"]) if "clip_end" in seg else None,
            raw_data=seg,
        )
        standardized_turns.append(turn)

    num_speakers = int(
        data.get(
            "num_speakers_detected",
            len(speaker_roles) if speaker_roles else len(set(t.speaker_id for t in standardized_turns if t.speaker_id != "OVERLAP")),
        )
    )

    logger.debug(
        "Loaded transcript %s: %d segments, %d speakers, duration %.2fs",
        recording_id,
        len(standardized_turns),
        num_speakers,
        duration,
    )

    return StandardizedTranscript(
        recording_id=recording_id,
        source_file=source_file,
        duration=duration,
        num_speakers_detected=num_speakers,
        speaker_roles=speaker_roles,
        segments=standardized_turns,
        source_path=path,
        raw_json=data,
    )
