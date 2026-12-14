# Machine learning

Core machine-learning code for **Fully Integrated Piezoionic Ionogel Robotic Skin for Tactile Material Recognition**.

| File | Purpose |
| --- | --- |
| `tactile_models.py` | Original 3D-CNN, ConvLSTM and TCN architectures, class order, and evaluation metrics. |
| `prepare_tactile_data.py` | Read acquisition CSVs or combine sequence archives; extract the signed 5 s observation window and define the fixed 64-PAD spatial mapping. |
| `train_tactile_models.py` | Trial-level splitting, training-only normalization, training, validation-based checkpoint selection, and internal holdout evaluation. |
| `evaluate_tactile_models.py` | Evaluate supplied frozen checkpoints on independent trials and export predictions, confusion matrices, accuracy, and macro-F1. |

The four scripts are self-contained within this directory. They do not import the host application or robotic-hand SDK. Runtime dependencies are Python, NumPy, PyTorch (supporting `torch.load(..., weights_only=True)`), and scikit-learn. There are no environment or installer files in this release.

**This directory contains source code only. Experimental data and trained checkpoint files are supplied separately and are not included here.** SVM baseline and observation-duration analyses are outside this four-script release.

## Input format

A sequence archive is an `.npz` file with:

- `sequence`: float array of shape `(N, 200, 64)`, signed baseline-subtracted voltage in volts, physical PAD order 1–64.
- `y`: integer labels of shape `(N,)` in the fixed order below.
- `trial_id`: unique text identifiers of shape `(N,)`; arrays requiring pickle are not accepted.
- `classes`: optional text array; when present it must match the fixed class order.

Class order: `0 = baseball`, `1 = tennis_ball`, `2 = soft_sponge_ball`, `3 = silicone_ball`.

Raw inputs use the host-software trial structure:

```text
trials/
  <session_id>/
    <trial_id>/
      trial.json
      raw.csv
      delta.csv
```

The CSV files must identify physical palm PADs and voltage units. `trial.json` supplies the reference voltage, frame count, object label, and `move`/`release` stage-event times. A trial-list CSV must contain `session_id` and `trial_id`; optional `object_id` or `true` labels are checked against the metadata. Use an explicit inclusion list agreed before evaluating outcomes.

The extraction retains signed voltage and interpolates the first 5 s after the `move` event onto 200 samples at 25 ms spacing. This is the model input sampling interval. It should not be interpreted as a hardware maximum frame rate. No normalization is fitted by the preparation command.

## Prepare sequences

Run commands from this directory. Replace example paths with your supplied data paths. Choose a new output path for each run.

```bash
python prepare_tactile_data.py \
  --trial-manifest /path/to/trial_manifest.csv \
  --trials-root /path/to/trials \
  --output /path/to/prepared_sequences.npz
```

Alternatively, combine already prepared archives in the specified order:

```bash
python prepare_tactile_data.py \
  --inputs /path/to/development_part1.npz /path/to/development_part2.npz \
  --output /path/to/development.npz
```

Duplicate trial IDs, invalid shapes and non-finite values are rejected. Preparation never overwrites an existing output file.

## Train

```bash
python train_tactile_models.py \
  --inputs /path/to/development.npz \
  --split-manifest /path/to/split_manifest.csv \
  --output-dir /path/to/new_training_run
```

A split manifest contains `partition` (`train`, `validation`, or `test`) and `trial_id`, with optional `object_id`. Every input trial must occur exactly once, and each partition must include all four classes. Manifest row order is retained within each partition.

Without `--split-manifest`, the code applies the original deterministic split (`20260922`) to 419 development trials: 329 training, 80 validation and 10 internal test trials. Reproducing this split requires the original input order: the 164-trial archive followed by the 255-trial archive. Supplying the archived split manifest is preferable when input order may differ. The separate 126 evaluation trials must not be included in development inputs.

Original training defaults:

- Models: ConvLSTM, 3D-CNN and TCN; seeds: 11, 22 and 33.
- Per-PAD mean and standard deviation fitted on the training partition only.
- AdamW, learning rate 0.001, weight decay 0.001, batch size 16, gradient clipping at norm 1.
- At most 120 epochs; patience 20 epochs. Best epoch is selected by validation macro-F1, with validation loss used to break ties.
- Selected seed per architecture uses validation macro-F1, then validation loss, then seed number.
- Every requested run is frozen before any internal test inference.

Optional `--models cnn3d`, `--seeds 33`, `--max-epochs 1` and `--threads 2` control the run. Changing models, seeds or epochs changes the experiment; a short smoke test is not a reproduction of the reported training.

Spatial models receive a `(N, 200, 2, 10, 9)` tensor: normalized signed voltage and a fixed PAD occupancy mask. The TCN receives `(N, 64, 200)`. The spatial mapping is embedded in `prepare_tactile_data.py` and saved with each trained checkpoint.

Outputs include checkpoints, normalization statistics, split manifest, training history, source hashes and internal test results. Output directories must be new or empty; existing analyses are not overwritten.

## Evaluate frozen models

```bash
python evaluate_tactile_models.py \
  --inputs /path/to/test40.npz /path/to/test42.npz /path/to/test44.npz \
  --checkpoints cnn3d=/path/to/cnn3d_seed33.pt \
                convlstm=/path/to/convlstm_seed11.pt \
                tcn=/path/to/tcn_seed11.pt \
  --output-dir /path/to/new_evaluation
```

One or more `MODEL=PATH` items may be supplied. Checkpoints must contain the architecture state, `mean`, `std`, `classes`, `pad_mapping`, and `run` metadata produced by the training script or the original study training pipeline.

Evaluation uses the checkpoint statistics and mapping without refitting. It exports `predictions.csv`, `results.json` and input/source checksums. Trial overlap is rejected when development IDs are present in a checkpoint. Older study checkpoints do not contain those IDs, so independence must also be checked against the supplied development manifest.

Using the original archived checkpoints and 126 independent evaluation inputs, this release reproduced:

| Model | Checkpoint seed | Correct / total | Accuracy |
| --- | --- | --- | --- |
| 3D-CNN | 33 | 124 / 126 | 98.4% |
| ConvLSTM | 11 | 118 / 126 | 93.7% |
| TCN | 11 | 118 / 126 | 93.7% |

These numbers refer to the frozen archived models and that specific evaluation cohort. They are not guaranteed outcomes of retraining on different data or software versions. The 10-trial internal holdout is distinct from this 126-trial evaluation.
