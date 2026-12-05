"""Simulated annealing for Basic Pitch MIDI post-processing parameters.

Runs neural inference once; optimizes onset/frame thresholds and minimum
note length using reference MIDI and onset-only note F1.

Example:
    python src/optimize_sa.py data/audio/piano_test.wav
    python src/optimize_sa.py data/audio/complex_synth.wav --iterations 100 --seed 42
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import mir_eval
import numpy as np
import pretty_midi
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP
from basic_pitch.inference import Model, run_inference
from basic_pitch.note_creation import model_output_to_notes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE = PROJECT_ROOT / "data" / "midi_reference" / "piano_test.mid"
RESULT_ROOT = PROJECT_ROOT / "results" / "optimization"

# Basic Pitch defaults and search bounds (milliseconds for note length).
DEFAULT = (0.50, 0.30, 127.7)
BOUNDS = ((0.20, 0.90), (0.10, 0.80), (50.0, 350.0))
STEPS = (0.06, 0.06, 35.0)


def load_reference(path):
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = sorted(
        (n for inst in midi.instruments if not inst.is_drum
         for n in inst.notes if n.end > n.start),
        key=lambda n: (n.start, n.pitch),
    )
    if not notes:
        raise ValueError(f"Reference contains no non-drum notes: {path}")
    intervals = np.array([(n.start, n.end) for n in notes], dtype=float)
    pitches = np.array([pretty_midi.note_number_to_hz(n.pitch) for n in notes])
    return intervals, pitches


def score_midi(midi, ref_intervals, ref_pitches, onset_tolerance):
    notes = [n for inst in midi.instruments if not inst.is_drum
             for n in inst.notes if n.end > n.start]
    count = len(notes)
    if count == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0,
                "fp": 0, "fn": len(ref_pitches), "predicted_notes": 0}
    intervals = np.array([(n.start, n.end) for n in notes], dtype=float)
    pitches = np.array([pretty_midi.note_number_to_hz(n.pitch) for n in notes])
    matches = mir_eval.transcription.match_notes(
        ref_intervals, ref_pitches, intervals, pitches,
        onset_tolerance=onset_tolerance, pitch_tolerance=50.0,
        offset_ratio=None,
    )
    tp = len(matches)
    precision = tp / count
    recall = tp / len(ref_pitches)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp,
            "fp": count - tp, "fn": len(ref_pitches) - tp, "predicted_notes": count}


def clamp_parameters(parameters):
    return tuple(max(lo, min(hi, value)) for value, (lo, hi)
                 in zip(parameters, BOUNDS))


def propose(current, rng):
    # Modify one variable per proposal for interpretable local search.
    index = rng.randrange(len(current))
    new = list(current)
    new[index] += rng.gauss(0.0, STEPS[index])
    return clamp_parameters(new)


def decode(model_output, parameters):
    onset, frame, length_ms = parameters
    # Conversion matches basic_pitch.inference.predict().
    min_note_frames = max(1, int(np.round(
        length_ms / 1000.0 * AUDIO_SAMPLE_RATE / FFT_HOP
    )))
    return model_output_to_notes(
        model_output, onset_thresh=onset, frame_thresh=frame,
        min_note_len=min_note_frames, min_freq=None, max_freq=None,
        multiple_pitch_bends=False, melodia_trick=True,
    )[0]


def optimize(audio_path, reference_path, iterations, seed, onset_tolerance,
             start_temp, cooling):
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference MIDI not found: {reference_path}")

    ref_intervals, ref_pitches = load_reference(reference_path)
    print(f"Running Basic Pitch inference once: {audio_path.name}", flush=True)
    model = Model(ICASSP_2022_MODEL_PATH)
    model_output = run_inference(str(audio_path), model)
    print("Optimizing MIDI post-processing parameters...", flush=True)
    rng = random.Random(seed)
    cache = {}

    def evaluate(params):
        # Cache repeated proposals, and quantize the effective frame length.
        key = (round(params[0], 5), round(params[1], 5),
               max(1, int(np.round(params[2] / 1000 * AUDIO_SAMPLE_RATE / FFT_HOP))))
        if key not in cache:
            midi = decode(model_output, params)
            metrics = score_midi(midi, ref_intervals, ref_pitches, onset_tolerance)
            cache[key] = metrics
        return cache[key]

    current = DEFAULT
    current_metrics = evaluate(current)
    baseline = dict(current_metrics)
    best = current
    best_metrics = dict(current_metrics)
    history = []

    for iteration in range(1, iterations + 1):
        temperature = start_temp * cooling ** (iteration - 1)
        candidate = propose(current, rng)
        candidate_metrics = evaluate(candidate)
        delta = candidate_metrics["f1"] - current_metrics["f1"]
        accepted = delta >= 0 or rng.random() < math.exp(delta / temperature)
        if accepted:
            current, current_metrics = candidate, candidate_metrics
        if current_metrics["f1"] > best_metrics["f1"]:
            best, best_metrics = current, dict(current_metrics)
        history.append({
            "iteration": iteration, "temperature": temperature,
            "accepted": int(accepted),
            "current_f1": current_metrics["f1"], "best_f1": best_metrics["f1"],
            "onset_threshold": current[0], "frame_threshold": current[1],
            "minimum_note_length_ms": current[2],
        })
        if iteration == 1 or iteration % 10 == 0 or iteration == iterations:
            print(f"Iteration {iteration:3d}/{iterations}: "
                  f"current F1={current_metrics['f1']:.4f}, "
                  f"best F1={best_metrics['f1']:.4f}")

    result_dir = RESULT_ROOT / audio_path.stem
    result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    midi_path = result_dir / "optimized.mid"
    decode(model_output, best).write(str(midi_path))
    summary = {
        "audio": str(audio_path), "reference": str(reference_path),
        "iterations": iterations, "seed": seed, "onset_tolerance": onset_tolerance,
        "baseline_parameters": dict(zip(
            ["onset_threshold", "frame_threshold", "minimum_note_length_ms"], DEFAULT)),
        "optimized_parameters": dict(zip(
            ["onset_threshold", "frame_threshold", "minimum_note_length_ms"], best)),
        "baseline_metrics": baseline, "optimized_metrics": best_metrics,
        "unique_evaluations": len(cache),
    }
    with (result_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nRESULTS")
    print(f"Default F1:   {baseline['f1']:.4f}")
    print(f"Optimized F1: {best_metrics['f1']:.4f}")
    print(f"F1 change:    {best_metrics['f1'] - baseline['f1']:+.4f}")
    print(f"Best thresholds: onset={best[0]:.4f}, frame={best[1]:.4f}, "
          f"min note length={best[2]:.1f} ms")
    print(f"Results: {result_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="WAV file to optimize")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="Ground truth MIDI (default: data/midi_reference/piano_test.mid)")
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--onset-tolerance", type=float, default=0.05,
                        help="Fixed scoring onset tolerance in seconds")
    parser.add_argument("--start-temp", type=float, default=0.05,
                        help="Initial annealing temperature on the F1 scale")
    parser.add_argument("--cooling", type=float, default=0.97,
                        help="Temperature multiplier per iteration")
    args = parser.parse_args()
    if args.iterations < 1 or args.onset_tolerance <= 0 or args.start_temp <= 0:
        parser.error("Iterations, onset tolerance, and start temperature must be positive")
    if not 0 < args.cooling < 1:
        parser.error("--cooling must be between 0 and 1")
    optimize(args.audio.resolve(), args.reference.resolve(), args.iterations,
             args.seed, args.onset_tolerance, args.start_temp, args.cooling)


if __name__ == "__main__":
    main()
