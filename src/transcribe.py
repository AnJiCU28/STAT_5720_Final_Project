
"""
Transcribe audio into MIDI using Spotify Basic Pitch.

Outputs:
    - MIDI file containing the predicted notes
    - CSV file containing note-level predictions

Usage:
    python src/transcribe.py data/audio/Piano_Render.wav
"""

import argparse
import csv
from pathlib import Path

from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import Model, predict


# Locate the project directory relative to this script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MIDI_OUTPUT = PROJECT_ROOT / "results" / "midi"
CSV_OUTPUT = PROJECT_ROOT / "results" / "csv"


def transcribe_audio(audio_path: Path):
    """Run Basic Pitch and save MIDI and CSV predictions."""

    audio_path = audio_path.resolve()

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    # Create output directories automatically.
    MIDI_OUTPUT.mkdir(parents=True, exist_ok=True)
    CSV_OUTPUT.mkdir(parents=True, exist_ok=True)

    print(f"Analyzing: {audio_path.name}")

    # Load pretrained Basic Pitch model.
    model = Model(ICASSP_2022_MODEL_PATH)

    # Perform audio-to-MIDI transcription.
    model_output, midi_data, note_events = predict(
        audio_path,
        model,
    )

    # Save the generated MIDI.
    midi_path = MIDI_OUTPUT / f"{audio_path.stem}_predicted.mid"
    midi_data.write(str(midi_path))

    # Save individual detected notes to CSV.
    csv_path = CSV_OUTPUT / f"{audio_path.stem}_notes.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "start_time",
            "end_time",
            "pitch",
            "amplitude",
            "pitch_bends",
        ])

        for note in note_events:
            start, end, pitch, amplitude, bends = note

            writer.writerow([
                start,
                end,
                pitch,
                amplitude,
                str(bends) if bends is not None else "",
            ])

    print(f"Detected notes: {len(note_events)}")
    print(f"Saved MIDI: {midi_path}")
    print(f"Saved CSV: {csv_path}")

    return midi_path, csv_path


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio using Basic Pitch"
    )

    parser.add_argument(
        "audio",
        type=Path,
        help="Path to an input audio file",
    )

    args = parser.parse_args()

    transcribe_audio(args.audio)


if __name__ == "__main__":
    main()

