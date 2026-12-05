
"""
Evaluate Basic Pitch MIDI transcriptions.

Compares reference MIDI files against predicted MIDI files
using note-level pitch and onset matching.

Outputs:
    results/evaluation/evaluation_summary.csv

Usage:
    python src/evaluate.py
    python src/evaluate.py --onset-tolerance 0.1
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pretty_midi
import mir_eval


# ============================================================
# 1. DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REFERENCE_DIR = PROJECT_ROOT / "data" / "midi_reference"
PREDICTED_DIR = PROJECT_ROOT / "results" / "midi"
OUTPUT_DIR = PROJECT_ROOT / "results" / "evaluation"


# ============================================================
# 2. MIDI EXTRACTION
# ============================================================

def load_midi_notes(midi_path):
    """
    Extract notes from every non-drum instrument track.

    Returns:
        intervals: shape (N, 2), containing onset and offset
        pitches: shape (N,), containing pitch frequencies in Hz
        count: number of notes
    """

    midi = pretty_midi.PrettyMIDI(str(midi_path))

    notes = []

    for instrument in midi.instruments:
        if instrument.is_drum:
            continue

        for note in instrument.notes:
            if note.end > note.start:
                notes.append(note)

    # Sort notes by onset time, then MIDI pitch.
    notes.sort(key=lambda note: (note.start, note.pitch))

    if not notes:
        return (
            np.empty((0, 2), dtype=float),
            np.empty(0, dtype=float),
            0,
        )

    intervals = np.array(
        [[note.start, note.end] for note in notes],
        dtype=float,
    )

    # mir_eval requires frequencies in Hz, not MIDI numbers.
    pitches = np.array(
        [pretty_midi.note_number_to_hz(note.pitch)
         for note in notes],
        dtype=float,
    )

    return intervals, pitches, len(notes)


# ============================================================
# 3. EVALUATION
# ============================================================

def evaluate_pair(reference_path, predicted_path,
                  onset_tolerance=0.05):
    """
    Match notes based on pitch and onset time.

    Note offsets (durations) are ignored.

    A one-to-one matching prevents duplicate predictions from
    receiving multiple true-positive credits.
    """

    ref_intervals, ref_pitches, n_ref = load_midi_notes(
        reference_path
    )

    pred_intervals, pred_pitches, n_pred = load_midi_notes(
        predicted_path
    )

    if n_ref == 0:
        raise ValueError(
            f"Reference MIDI contains no notes: {reference_path}"
        )

    # Find one-to-one note matches.
    matches = mir_eval.transcription.match_notes(
        ref_intervals,
        ref_pitches,
        pred_intervals,
        pred_pitches,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=50.0,
        offset_ratio=None,
    ) if n_pred > 0 else []

    # Classification counts.
    tp = len(matches)
    fp = n_pred - tp
    fn = n_ref - tp

    # Calculate metrics.
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    return {
        "file": reference_path.stem,
        "reference_notes": n_ref,
        "predicted_notes": n_pred,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "F1": f1,
    }


# ============================================================
# 4. BATCH EVALUATION
# ============================================================


# ============================================================
# 4. BATCH EVALUATION
# ============================================================

def evaluate_all(onset_tolerance=0.05):
    """Evaluate all predicted MIDI files against one reference MIDI."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Reference MIDI used for all comparisons.
    reference_path = REFERENCE_DIR / "piano_test.mid"

    if not reference_path.is_file():
        raise FileNotFoundError(
            f"Reference MIDI not found: {reference_path}"
        )

    if not PREDICTED_DIR.is_dir():
        raise FileNotFoundError(
            f"Predicted directory not found: {PREDICTED_DIR}"
        )

    # Find all predicted MIDI files.
    predicted_files = sorted(
        list(PREDICTED_DIR.glob("*.mid")) +
        list(PREDICTED_DIR.glob("*.midi"))
    )

    if not predicted_files:
        raise FileNotFoundError(
            f"No predicted MIDI files found in {PREDICTED_DIR}"
        )

    results = []

    print("\nBASIC PITCH TRANSCRIPTION EVALUATION")
    print("=" * 65)
    print(f"Reference MIDI: {reference_path.name}")
    print(f"Onset tolerance: {onset_tolerance:.3f} seconds\n")

    for predicted_path in predicted_files:

        result = evaluate_pair(
            reference_path,
            predicted_path,
            onset_tolerance,
        )

        # Identify which audio recording was evaluated.
        result["file"] = predicted_path.stem.removesuffix(
            "_predicted"
        )

        results.append(result)

        print(f"File: {result['file']}")
        print(f"  Reference notes: {result['reference_notes']}")
        print(f"  Predicted notes: {result['predicted_notes']}")
        print(f"  TP: {result['TP']}")
        print(f"  FP: {result['FP']}")
        print(f"  FN: {result['FN']}")
        print(f"  Precision: {result['precision']:.4f}")
        print(f"  Recall:    {result['recall']:.4f}")
        print(f"  F1-score:  {result['F1']:.4f}")
        print("-" * 65)

    # Export results.
    output_path = OUTPUT_DIR / "evaluation_summary.csv"

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    # Calculate average performance across recordings.
    mean_precision = np.mean(
        [r["precision"] for r in results]
    )
    mean_recall = np.mean(
        [r["recall"] for r in results]
    )
    mean_f1 = np.mean(
        [r["F1"] for r in results]
    )

    print("\nOVERALL RESULTS")
    print("=" * 65)
    print(f"Evaluated files: {len(results)}")
    print(f"Mean Precision: {mean_precision:.4f}")
    print(f"Mean Recall:    {mean_recall:.4f}")
    print(f"Mean F1-score:  {mean_f1:.4f}")
    print(f"\nResults saved to: {output_path}")


# ============================================================
# 5. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate Basic Pitch MIDI predictions"
    )

    parser.add_argument(
        "--onset-tolerance",
        type=float,
        default=0.05,
        help="Maximum onset timing error in seconds (default: 0.05)",
    )

    args = parser.parse_args()

    if args.onset_tolerance <= 0:
        parser.error("--onset-tolerance must be positive.")

    evaluate_all(args.onset_tolerance)


if __name__ == "__main__":
    main()
