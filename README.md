# Automatic Music Transcription Under Sonic Complexity

An applied machine learning project evaluating how **instrument timbre, overlapping instruments, and added pink noise** affect audio-to-MIDI transcription with [Spotify Basic Pitch](https://github.com/spotify/basic-pitch). The project also explores **simulated annealing** as a way to improve note-level transcription accuracy by tuning MIDI post-processing parameters **without retraining the neural network**.

## Research questions

1. How does transcription accuracy change when the same music is rendered with different instrument timbres, instrument combinations, and noise levels?
2. How sensitive are the evaluation results to the allowed note-onset timing error (50 ms versus 100 ms)?
3. Can simulated annealing improve Basic Pitch's transcription accuracy by tuning its onset threshold, frame threshold, and minimum note length?

## Dataset and experimental design

The originial MIDI contains a passage of **Giant Steps**. It was rendered to WAV audio using instruments and effects in a controlled environment, keeping the underlying musical material consistent. The original MIDI is the reference against which Basic Pitch's predicted MIDI notes are scored.

**28 recordings** were evaluated:

| Experiment | Recordings | Description |
| --- | ---: | --- |
| Solo instruments | 4 | Piano, guitar, simple synthesizer, complex synthesizer |
| Layered instruments | 12 | Pairs of instruments in upper/lower registers |
| Added pink noise | 12 | Quiet, medium, and loud noise variants for each instrument |

The reported reference contains **107 note events**. The labels in the evaluation CSVs use the original file names (for example, `Guitar_Render`, `GH_PL_Render`, and `SSNQ_Render`). For layered recordings, `G` = guitar, `P` = piano, `SC` = complex synth, `SS` = simple synth, `H` = upper register, and `L` = lower register. For noise variants, `NQ`, `NM`, and `NL` designate quiet, medium, and loud pink noise. These are production-setting labels, **not measured signal-to-noise ratios (SNRs)**.

> **Reference-MIDI assumption:** A single reference MIDI is used throughout the current evaluation. This comparison is valid only when the expected note events and their timing are the same across the rendered conditions. If the musical parts differ, construct the corresponding combined reference MIDI.

## Repository layout

The layout below is the intended organization of the project. Some data files and optional plots may not be included in the public repository due to file size.

```text
Final_Project/
├── data/
│   ├── audio/                        # Rendered .wav recordings
│   └── midi_reference/
│       └── piano_test.mid            # Ground-truth MIDI
├── docs/                             # Referenced documentation
├── results/
│   ├── midi/                         # Predicted .mid files
│   ├── csv/                          # Predicted note-event CSV files
│   ├── evaluation/                   # Evaluation summary CSVs
│   ├── optimization/                 # Per-recording optimization outputs
│   └── figures/                      # Figures exported as PNG/PDF
├── src/
│   ├── transcribe.py                 # WAV -> predicted MIDI / note-event CSV
│   ├── evaluate.py                   # Reference vs. predicted MIDI metrics
│   ├── optimize_sa.py                # Simulated annealing of post-processing
│   └── create_report_figures.py      # Figures/tables for the report
├── requirements.txt                  # Python dependencies (if provided)
└── README.md
```

## Setup

**Recommended environment:** Python 3.10 and a virtual environment. The project was developed on Windows with VS Code and Git Bash.

From the project root:

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows Git Bash
# On macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install basic-pitch==0.4.0 pretty_midi mir_eval numpy matplotlib
```

If you have a complete `requirements.txt`, you can instead install with `python -m pip install -r requirements.txt`. Basic Pitch can emit warnings about unavailable optional inference backends; those warnings are not necessarily errors if a supported backend is installed and inference runs successfully.

## Reproducing the experiments

Run the commands from the **project root**. Python scripts are stored in `src/` and project data in `data/`.

### 1. Transcribe the WAV recordings

The `transcribe.py` script loads the pretrained Basic Pitch model and exports a predicted MIDI transcription and note-event CSV. It uses the model's default post-processing configuration for the baseline experiment.

```bash
python src/transcribe.py
```

The project's transcription outputs are organized under `results/midi/` and `results/csv/`. Ensure your script's configured input directory points to `data/audio/` before running it; consult its source for any additional arguments or path settings.

### 2. Evaluate the predicted MIDI

The `evaluate.py` script uses `pretty_midi` to read MIDI notes and `mir_eval` to match predicted note events to the reference. The baseline evaluates notes against `data/midi_reference/piano_test.mid`.

```bash
python src/evaluate.py
```

The evaluation summary CSV contains `file`, `reference_notes`, `predicted_notes`, `TP`, `FP`, `FN`, `precision`, `recall`, and `F1`. The reported experiment includes separate summaries for **50 ms** and **100 ms** onset tolerances, such as:

```text
results/evaluation/evaluation_onset_50ms_summary.csv
results/evaluation/evaluation_summary._100ms.csv
```

The exact CLI for selecting the onset tolerance depends on the version of `evaluate.py` in your repository; set its onset-matching configuration and rerun to create both summaries. Do **not** treat the 100 ms comparison as a new transcription: only the matching criterion changes.

**Evaluation rules**

- A matching note must have a pitch within **50 cents** of the reference.
- Note onset must fall within **0.05 s (50 ms)** or **0.10 s (100 ms)** of the reference onset.
- Note offsets and durations are **not** considered for matching (`offset_ratio=None`).
- Matches are one-to-one; a predicted note cannot count for multiple reference notes.

From the matched notes:

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 * Precision * Recall / (Precision + Recall)
```

### 3. Optimize a solo recording with simulated annealing

`optimize_sa.py` performs neural-network inference **once** per WAV file, then repeatedly decodes its output with candidate post-processing settings. The objective is to **minimize `1 - F1`**, equivalent to maximizing F1 against a known reference MIDI.

Example:

```bash
python src/optimize_sa.py data/audio/complex_synth.wav --iterations 80 --seed 42
```

To specify another reference MIDI or evaluation tolerance:

```bash
python src/optimize_sa.py data/audio/piano_test.wav \
  --reference data/midi_reference/piano_test.mid \
  --iterations 80 --seed 42 --onset-tolerance 0.05
```

**Optimization configuration** (defaults in `optimize_sa.py`):

| Setting | Value |
| --- | --- |
| Initial onset threshold | `0.50` |
| Initial frame threshold | `0.30` |
| Initial minimum note length | `127.7 ms` |
| Onset-threshold bounds | `0.20`–`0.90` |
| Frame-threshold bounds | `0.10`–`0.80` |
| Minimum-note-length bounds | `50`–`350 ms` |
| Gaussian proposal step sizes | `0.06`, `0.06`, `35 ms` |
| Parameters changed per proposal | One, selected randomly |
| Iterations | `80` |
| Random seed | `42` |
| Initial temperature | `0.05` |
| Cooling multiplier | `0.97` |
| Optimization onset tolerance | `0.05 s` |

The temperature at iteration `k` is `T(k) = 0.05 * 0.97^(k-1)`. Better candidates are accepted; worse candidates may also be accepted based on the current temperature to explore beyond local optima. The best observed parameters are retained regardless of whether a worse intermediate state is accepted.

The optimization output for `data/audio/complex_synth.wav` is written to:

```text
results/optimization/complex_synth/
├── optimized.mid      # MIDI decoded using the best parameters
├── history.csv        # Per-iteration F1, temperature, acceptance, parameters
└── summary.json       # Baseline/optimized scores and best configuration
```

The script's default reference path is `data/midi_reference/piano_test.mid`; provide `--reference` if another recording requires a different ground truth. The optimized F1 is measured **on the recording used to select the parameters** and is therefore an in-sample score.

### 4. Generate figures for the report

After generating both evaluation summaries and any optimization histories:

```bash
python src/create_report_figures.py
```

If your evaluation CSVs are elsewhere, provide explicit paths:

```bash
python src/create_report_figures.py \
  --eval50 results/evaluation/evaluation_onset_50ms_summary.csv \
  --eval100 results/evaluation/evaluation_summary._100ms.csv \
  --optimization-root results/optimization \
  --out results/figures
```

Expected figures (PNG and PDF) include:

- `solo_instrument_table`
- `layered_instruments_bar_chart`
- `noise_conditions_bar_chart`
- `simulated_annealing_convergence` — generated when at least one optimization `history.csv` is found

A `solo_results_table.csv` is also exported. Figures are intended for the project report and presentation.

## Results summary

The primary evaluation showed high solo-instrument F1 for piano and guitar, with lower performance for the two synthesizers. A larger allowable onset error particularly affected the simple synthesizer:

| Instrument | F1 at 50 ms | F1 at 100 ms | Change |
| --- | ---: | ---: | ---: |
| Guitar | 0.877 | 0.885 | +0.009 |
| Piano | 0.843 | 0.852 | +0.009 |
| Complex synth | 0.273 | 0.315 | +0.042 |
| Simple synth | 0.167 | 0.296 | +0.130 |

Layering tended to reduce accuracy for combinations involving synthesizers, although results varied with instrument pairing and register. In the noise tests, quiet pink noise increased F1 for three of the four instruments, whereas loud pink noise generally reduced accuracy substantially. These are observations from the tested passage and rendering conditions; they do not establish that added noise generally improves transcription.

Simulated annealing improved **all four solo-instrument recordings** in the reported experiment. The largest absolute improvement was observed for the simple synthesizer, **0.1667 → 0.3438** (`+0.1771` F1; about `106%` relative improvement). The smallest reported improvement was for piano (`+0.0886` F1).

## Limitations and future work

- **One musical passage:** The results may not transfer to different compositions, articulations, rhythms, or recording chains.
- **In-sample optimization:** Each solo recording was both calibrated and evaluated against the same ground truth. A separate held-out set is needed to establish generalization.
- **No instrument separation:** Basic Pitch generates pitch-level MIDI predictions but does not label which instrument plays each note.
- **Simplified evaluation:** The primary F1 excludes note offsets and durations, and performance changes when the onset tolerance is relaxed.
- **Noise labels:** Quiet, medium, and loud reflect rendering settings rather than calibrated SNR measurements.

A proposed extension is **instrument-specific calibration**: optimize a shared parameter profile using several labeled recordings from a particular instrument or synthesizer patch, then evaluate it on **new, unseen** music played with that same sound. Performance on full instrument mixtures would require separate evaluation.

## Project report and references

The accompanying report, *Automatic Music Transcription Under Sonic Complexity*, describes the experimental rationale, methods, complete results, and interpretation.

- Bittner, R. M., et al. (2022). *A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation*. [Paper](https://arxiv.org/abs/2203.09893).
- Spotify. [Basic Pitch — source code and documentation](https://github.com/spotify/basic-pitch).
- Raffel, C., & Ellis, D. P. W. (2014). *Intuitive Analysis, Creation and Manipulation of MIDI Data with pretty_midi*. [Repository](https://github.com/craffel/pretty-midi).
- Raffel, C., et al. (2014). *mir_eval: A Transparent Implementation of Common MIR Metrics*. [Documentation](https://craffel.github.io/mir_eval/).
- Kirkpatrick, S., Gelatt, C. D., Jr., & Vecchi, M. P. (1983). *Optimization by Simulated Annealing*. *Science*, 220(4598), 671–680.

## Acknowledgment

Basic Pitch is developed and maintained by Spotify and its contributors. This project evaluates and optimizes the pretrained model's **MIDI post-processing**; it does not claim to train or fine-tune the neural-network weights.
