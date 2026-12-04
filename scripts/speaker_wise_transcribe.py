#!/usr/bin/env python3
"""
CLI Script for Speaker-Wise Diarized Transcription.

Orchestrates the sequential speaker-turn extraction pipeline:
1. Diarizes input audio using remote Pyannote API on Port 7092.
2. Extracts audio slices per speaker turn with configurable boundary padding.
3. Transcribes each clip sequentially using remote Bodhan AI API on Port 7091.
4. Preserves true speech timestamps separately from padded clip boundaries.
5. Preserves all overlapping speaker turns without winner-take-all suppression.
6. Saves detailed JSON and companion formatted TXT to output/speaker_wise_bodhan/.

Usage Examples:
    # Transcribe single file with default 200ms padding and auto speaker detection
    python scripts/speaker_wise_transcribe.py --input output/processed_audio/test_5s.wav

    # Transcribe with custom padding (e.g. 150ms) and constrained 2 speakers
    python scripts/speaker_wise_transcribe.py --input output/processed_audio/call_001.wav --padding-ms 150 --num-speakers 2

    # Process all standardized WAVs in processed_audio directory
    python scripts/speaker_wise_transcribe.py --input output/processed_audio/
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.core.config import get_settings
from app.diarization.pyannote_api_client import PyannoteAPIClient
from app.diarization.speaker_wise_transcriber import (
    SpeakerWiseTranscriber,
    SpeakerWiseTranscriptionError,
)

logger = logging.getLogger("call_audit.cli.speaker_wise")


def setup_logging(verbose: bool = False) -> None:
    """Configure console logging level and formatting."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Speaker-Wise Diarized Transcription using remote Pyannote API + Bodhan AI API."
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Path to 16kHz mono WAV audio file, or directory containing WAV files.",
    )
    parser.add_argument(
        "--recording-id",
        "-r",
        type=str,
        default=None,
        help="Optional recording identifier (defaults to file stem).",
    )
    parser.add_argument(
        "--padding-ms",
        type=float,
        default=200.0,
        help="Boundary padding in milliseconds to add before/after speaker turns (default: 200.0).",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Expected number of speakers (optional; omit for automatic detection).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="hi",
        help="Language code for Bodhan AI (default: 'hi').",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=None,
        help="Custom destination directory for output JSON and TXT (default: output/speaker_wise_bodhan).",
    )
    parser.add_argument(
        "--keep-temp-clips",
        action="store_true",
        help="Retain extracted temporary audio clips on disk under output/.tmp_clips/.",
    )
    parser.add_argument(
        "--no-reuse",
        action="store_true",
        help="Force re-transcription even if valid cached output exists.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly permit overwriting existing output JSON and TXT files when --no-reuse is specified.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose DEBUG level logging.",
    )
    return parser.parse_args()


def process_single_file(
    transcriber: SpeakerWiseTranscriber,
    wav_path: Path,
    recording_id: str = None,
    num_speakers: int = None,
    padding_ms: float = 200.0,
    lang: str = "hi",
    output_dir: Path = None,
    keep_temp_clips: bool = False,
    reuse_existing: bool = True,
    overwrite: bool = False,
) -> bool:
    """Process a single WAV file and print a summary."""
    rec_id = recording_id or wav_path.stem
    print(f"\n{'=' * 70}")
    print(f"Processing Recording: {rec_id}")
    print(f"Audio Path:           {wav_path}")
    print(f"Padding:              {padding_ms} ms")
    print(f"Num Speakers:         {num_speakers or 'Auto-detect'}")
    print(f"Language:             {lang}")
    print(f"Reuse Existing:       {reuse_existing}")
    print(f"Overwrite:            {overwrite}")
    print(f"{'=' * 70}\n")

    try:
        t0 = time.perf_counter()
        result = transcriber.process_recording(
            audio_path=wav_path,
            recording_id=rec_id,
            num_speakers=num_speakers,
            padding_ms=padding_ms,
            lang=lang,
            output_dir=output_dir,
            keep_temp_clips=keep_temp_clips,
            reuse_existing=reuse_existing,
            overwrite=overwrite,
        )
        elapsed = time.perf_counter() - t0

        print(f"\n{'-' * 70}")
        print(f"Processing Completed in {elapsed:.2f}s | Status: {result.status}")
        print(f"Speakers Detected:     {result.num_speakers_detected} {result.speaker_ids}")
        print(f"Total Turns:           {result.total_turns_extracted}")
        print(f"Successful / Empty / Failed: {result.successful_transcriptions} / {result.empty_transcriptions} / {result.failed_transcriptions}")
        print(f"Overlapping Segments:  {result.overlapping_segments_count}")
        print(f"Overlapping Pairs:     {result.overlapping_pairs_count}")
        print(f"Total Words:           {result.total_words}")
        print(f"Output JSON:           {output_dir / f'{rec_id}.json' if output_dir else result.recording_id}")
        print(f"{'-' * 70}\n")
        return True

    except FileExistsError as exc:
        logger.warning("FileExistsError for %s: %s", rec_id, exc)
        print(f"\n[REFUSED] {exc}")
        return False
    except Exception as exc:
        logger.error("Failed to process %s: %s", rec_id, exc, exc_info=True)
        print(f"\n[ERROR] Processing failed for {rec_id}: {exc}")
        return False


def main() -> int:
    """Main CLI entry point."""
    args = parse_args()
    setup_logging(args.verbose)
    settings = get_settings()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"[ERROR] Input path does not exist: {input_path}")
        return 1

    out_dir = Path(args.output_dir).resolve() if args.output_dir else settings.speaker_wise_bodhan_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    transcriber = SpeakerWiseTranscriber(
        settings=settings,
        padding_ms=args.padding_ms,
        bodhan_lang=args.lang,
    )

    if input_path.is_file():
        success = process_single_file(
            transcriber=transcriber,
            wav_path=input_path,
            recording_id=args.recording_id,
            num_speakers=args.num_speakers,
            padding_ms=args.padding_ms,
            lang=args.lang,
            output_dir=out_dir,
            keep_temp_clips=args.keep_temp_clips,
            reuse_existing=not args.no_reuse,
            overwrite=args.overwrite,
        )
        return 0 if success else 1
    elif input_path.is_dir():
        wav_files = sorted(list(input_path.glob("*.wav")))
        if not wav_files:
            print(f"[WARNING] No .wav files found in directory: {input_path}")
            return 0

        print(f"Found {len(wav_files)} WAV file(s) in {input_path}")
        success_count = 0
        for idx, wav in enumerate(wav_files, 1):
            print(f"\n[{idx}/{len(wav_files)}] {wav.name}")
            ok = process_single_file(
                transcriber=transcriber,
                wav_path=wav,
                num_speakers=args.num_speakers,
                padding_ms=args.padding_ms,
                lang=args.lang,
                output_dir=out_dir,
                keep_temp_clips=args.keep_temp_clips,
                reuse_existing=not args.no_reuse,
                overwrite=args.overwrite,
            )
            if ok:
                success_count += 1

        print(f"\nBatch Completed: {success_count}/{len(wav_files)} successful.")
        return 0 if success_count == len(wav_files) else 1
    else:
        print(f"[ERROR] Invalid input path: {input_path}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

