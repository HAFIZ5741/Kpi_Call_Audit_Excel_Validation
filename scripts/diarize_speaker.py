"""
Pure Speaker Diarization CLI Script (Pyannote Only).

Executes pure speaker diarization on a single processed audio file (.wav):
- Validates the input audio file
- Calls the remote Pyannote Speaker Diarization API (pyannote/speaker-diarization-community-1)
- Computes audio duration
- Saves pure diarization intervals (speaker_id, start, end, duration) to JSON and companion TXT
  under output/diarized_transcripts/speaker_diarization/
- Produces NO STT transcription text, NO Bodhan calls, NO role classification, NO KPI validation

Usage:
    python scripts/diarize_speaker.py --input output/processed_audio/KPI_testing2.wav
    python scripts/diarize_speaker.py --input output/processed_audio/KPI_testing2.wav --num-speakers 2
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings
from app.diarization.pyannote_api_client import PyannoteAPIClient, PyannoteAPIError
from app.diarization.speaker_wise_transcriber import save_pure_diarization

logger = logging.getLogger("call_audit.cli.diarize_speaker")


def parse_args(args: Optional[list] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Call Audit Automation - Pure Pyannote Speaker Diarization CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input audio file (e.g. 'output/processed_audio/KPI_testing2.wav')",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom destination directory for pure diarization JSON and TXT (default: output/diarized_transcripts/speaker_diarization)",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Optional expected speaker count. If omitted, Pyannote automatically detects speakers.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable detailed debug logging to console.",
    )
    return parser.parse_args(args)


def get_audio_duration(audio_path: Path) -> float:
    """
    Calculate audio duration in seconds using soundfile with standard wave fallback.
    """
    try:
        import soundfile as sf
        with sf.SoundFile(str(audio_path)) as f:
            return float(len(f)) / float(f.samplerate)
    except Exception:
        pass

    try:
        import wave
        with wave.open(str(audio_path), "rb") as wf:
            return float(wf.getnframes()) / float(wf.getframerate())
    except Exception:
        pass

    try:
        from app.audio.metadata import extract_metadata
        meta = extract_metadata(audio_path)
        return meta.duration_seconds
    except Exception:
        return 0.0


def format_duration(seconds: float) -> str:
    """Format duration in MM:SS format."""
    total_sec = max(0, int(round(seconds)))
    minutes = total_sec // 60
    sec = total_sec % 60
    return f"{minutes:02d}:{sec:02d}"


def print_summary(
    audio_filename: str,
    recording_id: str,
    turns_count: int,
    speakers_count: int,
    duration_str: str,
    json_path: Path,
    status: str = "SUCCESS",
) -> None:
    """Format and display executive console summary."""
    print("=" * 50)
    print("PURE SPEAKER DIARIZATION")
    print("=" * 50)
    print(f"Input: {audio_filename}\n")
    print("Pyannote processing completed.\n")
    print(f"Recording: {recording_id}")
    print(f"Turns detected: {turns_count}")
    print(f"Speakers detected: {speakers_count}")
    print(f"Duration: {duration_str}\n")
    print("Output:")
    print(f"{json_path}\n")
    print(f"Status: {status}")
    print("=" * 50)


def main(cli_args: Optional[list] = None) -> int:
    """Main CLI execution flow."""
    args = parse_args(cli_args)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    audio_path = Path(args.input).resolve()

    # 1. Validation: file existence
    if not audio_path.is_file():
        print(f"[ERROR] Input audio file does not exist: {audio_path}", file=sys.stderr)
        return 1

    # 2. Validation: audio format
    valid_extensions = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".mpeg"}
    if audio_path.suffix.lower() not in valid_extensions:
        print(
            f"[ERROR] Unsupported audio extension '{audio_path.suffix}'. "
            f"Expected one of: {sorted(list(valid_extensions))}",
            file=sys.stderr,
        )
        return 1

    # 3. Settings & output path resolution
    settings = get_settings()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else settings.speaker_diarization_dir

    recording_id = audio_path.stem

    # 4. Initialize Pyannote API client
    try:
        client = PyannoteAPIClient(settings=settings)
    except Exception as exc:
        print(f"[ERROR] Failed to initialize Pyannote client: {exc}", file=sys.stderr)
        return 1

    # 5. Diarize audio
    t0 = time.time()
    try:
        speaker_turns = client.diarize_file(audio_path, num_speakers=args.num_speakers)
    except PyannoteAPIError as exc:
        print(f"[ERROR] Pyannote diarization API error for '{audio_path.name}': {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected error during diarization: {exc}", file=sys.stderr)
        return 1
    diarization_time = round(time.time() - t0, 2)

    # 6. Calculate duration & metrics
    total_duration = get_audio_duration(audio_path)
    if total_duration <= 0.0 and speaker_turns:
        total_duration = max(t.end for t in speaker_turns)

    unique_speakers = sorted(list(set(t.speaker_id for t in speaker_turns)))

    # 7. Save pure diarization output
    try:
        json_path, _ = save_pure_diarization(
            speaker_turns=speaker_turns,
            recording_id=recording_id,
            source_file=audio_path.name,
            total_duration=total_duration,
            diarization_model=getattr(client, "model", "pyannote/speaker-diarization-community-1"),
            diarization_endpoint=getattr(client, "endpoint_url", "http://122.170.2.205:7092/diarize"),
            diarization_time_seconds=diarization_time,
            num_speakers_requested=args.num_speakers,
            output_dir=out_dir,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to save pure diarization output: {exc}", file=sys.stderr)
        return 1

    # 8. Print executive summary
    duration_str = format_duration(total_duration)
    print_summary(
        audio_filename=audio_path.name,
        recording_id=recording_id,
        turns_count=len(speaker_turns),
        speakers_count=len(unique_speakers),
        duration_str=duration_str,
        json_path=json_path,
        status="SUCCESS",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
