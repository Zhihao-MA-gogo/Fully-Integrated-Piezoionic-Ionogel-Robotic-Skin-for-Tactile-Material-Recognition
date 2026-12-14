# Machine learning

Code for **Fully Integrated Piezoionic Ionogel Robotic Skin for Tactile Material Recognition**.

| File | Purpose |
| --- | --- |
| `tactile_models.py` | 3D-CNN, ConvLSTM and TCN model definitions. |
| `prepare_tactile_data.py` | Prepare tactile sequences and map the 64 PADs to the palm layout. |
| `train_tactile_models.py` | Train models and select checkpoints using validation results. |
| `evaluate_tactile_models.py` | Evaluate trained models and export predictions and metrics. |

## Input format

Sequence data are stored in `.npz` files containing:

- `sequence`: shape `(N, 200, 64)`, signed baseline-subtracted voltage in volts, in physical PAD order 1–64.
- `y`: integer class labels, shape `(N,)`.
- `trial_id`: unique text identifiers, shape `(N,)`.
- `classes`: optional class-name array in the order below.

Class order: `0 = baseball`, `1 = tennis_ball`, `2 = soft_sponge_ball`, `3 = silicone_ball`.

Raw trial files use this structure:

```text
trials/
  <session_id>/
    <trial_id>/
      trial.json
      raw.csv
      delta.csv
```

`trial.json` provides the reference voltage, frame count, object label and stage-event times. The trial manifest CSV contains `session_id` and `trial_id`.

## Prepare sequences

Run from this directory and replace the example paths with your data paths.

```bash
python prepare_tactile_data.py \
  --trial-manifest /path/to/trial_manifest.csv \
  --trials-root /path/to/trials \
  --output /path/to/prepared_sequences.npz
```

To combine prepared sequence files:

```bash
python prepare_tactile_data.py \
  --inputs /path/to/development_part1.npz /path/to/development_part2.npz \
  --output /path/to/development.npz
```

## Train

```bash
python train_tactile_models.py \
  --inputs /path/to/development.npz \
  --split-manifest /path/to/split_manifest.csv \
  --output-dir /path/to/new_training_run
```

The split manifest CSV contains `partition` (`train`, `validation` or `test`) and `trial_id`.

Default training uses ConvLSTM, 3D-CNN and TCN with seeds 11, 22 and 33, AdamW (learning rate 0.001, weight decay 0.001), batch size 16, up to 120 epochs and early-stopping patience of 20 epochs.
