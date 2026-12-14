"""Prepare signed 5 s, 200-frame, 64-PAD tactile sequences.

Raw extraction follows the archived evaluate_frozen.py pipeline. CSV parsing
is shared in implementation with the released host software palm_data.py.
This module does not fit a normalization to test data. Training calls
fit_normalization using training indices only; evaluation uses checkpoint
statistics. Data and model weights are supplied separately.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from dataclasses import dataclass, field
import numpy as np
import torch
from tactile_models import CLASSES, H, W

PAD_MAPPING = [{'pad': 1, 'row': 0, 'column': 8, 'reference_x': 259.5, 'reference_y': 329.5}, {'pad': 2, 'row': 0, 'column': 7, 'reference_x': 259.5, 'reference_y': 414.5}, {'pad': 3, 'row': 0, 'column': 6, 'reference_x': 259.5, 'reference_y': 499.0}, {'pad': 4, 'row': 0, 'column': 5, 'reference_x': 259.5, 'reference_y': 584.0}, {'pad': 5, 'row': 0, 'column': 4, 'reference_x': 259.5, 'reference_y': 669.0}, {'pad': 6, 'row': 0, 'column': 3, 'reference_x': 259.5, 'reference_y': 754.0}, {'pad': 7, 'row': 0, 'column': 2, 'reference_x': 259.5, 'reference_y': 838.5}, {'pad': 8, 'row': 0, 'column': 1, 'reference_x': 259.5, 'reference_y': 923.5}, {'pad': 9, 'row': 1, 'column': 8, 'reference_x': 344.5, 'reference_y': 329.5}, {'pad': 10, 'row': 1, 'column': 7, 'reference_x': 344.5, 'reference_y': 414.5}, {'pad': 11, 'row': 1, 'column': 6, 'reference_x': 344.5, 'reference_y': 499.0}, {'pad': 12, 'row': 1, 'column': 5, 'reference_x': 344.5, 'reference_y': 584.0}, {'pad': 13, 'row': 1, 'column': 4, 'reference_x': 344.5, 'reference_y': 669.0}, {'pad': 14, 'row': 1, 'column': 3, 'reference_x': 344.5, 'reference_y': 754.0}, {'pad': 15, 'row': 1, 'column': 2, 'reference_x': 344.5, 'reference_y': 838.5}, {'pad': 16, 'row': 1, 'column': 1, 'reference_x': 344.5, 'reference_y': 923.5}, {'pad': 17, 'row': 2, 'column': 8, 'reference_x': 429.5, 'reference_y': 329.5}, {'pad': 18, 'row': 2, 'column': 7, 'reference_x': 429.5, 'reference_y': 414.5}, {'pad': 19, 'row': 2, 'column': 6, 'reference_x': 429.5, 'reference_y': 499.0}, {'pad': 20, 'row': 2, 'column': 5, 'reference_x': 429.5, 'reference_y': 584.0}, {'pad': 21, 'row': 2, 'column': 4, 'reference_x': 429.5, 'reference_y': 669.0}, {'pad': 22, 'row': 2, 'column': 3, 'reference_x': 429.5, 'reference_y': 754.0}, {'pad': 23, 'row': 2, 'column': 2, 'reference_x': 429.5, 'reference_y': 838.5}, {'pad': 24, 'row': 2, 'column': 1, 'reference_x': 429.5, 'reference_y': 923.5}, {'pad': 25, 'row': 2, 'column': 0, 'reference_x': 429.5, 'reference_y': 1003.5}, {'pad': 26, 'row': 3, 'column': 8, 'reference_x': 514.5, 'reference_y': 329.5}, {'pad': 27, 'row': 3, 'column': 7, 'reference_x': 514.5, 'reference_y': 414.5}, {'pad': 28, 'row': 3, 'column': 6, 'reference_x': 514.5, 'reference_y': 499.0}, {'pad': 29, 'row': 3, 'column': 5, 'reference_x': 514.5, 'reference_y': 584.0}, {'pad': 30, 'row': 3, 'column': 4, 'reference_x': 514.5, 'reference_y': 669.0}, {'pad': 31, 'row': 3, 'column': 3, 'reference_x': 514.5, 'reference_y': 754.0}, {'pad': 32, 'row': 3, 'column': 2, 'reference_x': 514.5, 'reference_y': 838.5}, {'pad': 33, 'row': 3, 'column': 1, 'reference_x': 514.5, 'reference_y': 923.5}, {'pad': 34, 'row': 3, 'column': 0, 'reference_x': 514.5, 'reference_y': 1003.5}, {'pad': 35, 'row': 4, 'column': 6, 'reference_x': 599.0, 'reference_y': 494.0}, {'pad': 36, 'row': 4, 'column': 5, 'reference_x': 599.0, 'reference_y': 579.0}, {'pad': 37, 'row': 4, 'column': 4, 'reference_x': 599.0, 'reference_y': 664.0}, {'pad': 38, 'row': 4, 'column': 3, 'reference_x': 599.5, 'reference_y': 749.0}, {'pad': 39, 'row': 4, 'column': 2, 'reference_x': 599.5, 'reference_y': 833.5}, {'pad': 40, 'row': 4, 'column': 1, 'reference_x': 599.5, 'reference_y': 918.5}, {'pad': 41, 'row': 4, 'column': 0, 'reference_x': 599.5, 'reference_y': 1003.5}, {'pad': 42, 'row': 5, 'column': 5, 'reference_x': 684.0, 'reference_y': 579.0}, {'pad': 43, 'row': 5, 'column': 4, 'reference_x': 684.0, 'reference_y': 664.0}, {'pad': 44, 'row': 5, 'column': 3, 'reference_x': 684.0, 'reference_y': 749.0}, {'pad': 45, 'row': 5, 'column': 2, 'reference_x': 684.0, 'reference_y': 833.5}, {'pad': 46, 'row': 5, 'column': 1, 'reference_x': 684.0, 'reference_y': 918.5}, {'pad': 47, 'row': 5, 'column': 0, 'reference_x': 684.0, 'reference_y': 1003.5}, {'pad': 48, 'row': 6, 'column': 5, 'reference_x': 769.0, 'reference_y': 579.0}, {'pad': 49, 'row': 6, 'column': 4, 'reference_x': 769.0, 'reference_y': 664.0}, {'pad': 50, 'row': 6, 'column': 3, 'reference_x': 769.0, 'reference_y': 749.0}, {'pad': 51, 'row': 6, 'column': 2, 'reference_x': 769.0, 'reference_y': 833.5}, {'pad': 52, 'row': 6, 'column': 1, 'reference_x': 769.0, 'reference_y': 918.5}, {'pad': 53, 'row': 6, 'column': 0, 'reference_x': 769.0, 'reference_y': 1003.5}, {'pad': 54, 'row': 7, 'column': 4, 'reference_x': 854.0, 'reference_y': 664.0}, {'pad': 55, 'row': 7, 'column': 3, 'reference_x': 854.0, 'reference_y': 749.0}, {'pad': 56, 'row': 7, 'column': 2, 'reference_x': 854.0, 'reference_y': 833.5}, {'pad': 57, 'row': 7, 'column': 1, 'reference_x': 854.0, 'reference_y': 918.5}, {'pad': 58, 'row': 7, 'column': 0, 'reference_x': 854.0, 'reference_y': 1003.5}, {'pad': 59, 'row': 8, 'column': 3, 'reference_x': 939.0, 'reference_y': 746.5}, {'pad': 60, 'row': 8, 'column': 2, 'reference_x': 939.0, 'reference_y': 833.5}, {'pad': 61, 'row': 8, 'column': 1, 'reference_x': 939.0, 'reference_y': 918.5}, {'pad': 62, 'row': 8, 'column': 0, 'reference_x': 939.0, 'reference_y': 1003.5}, {'pad': 63, 'row': 9, 'column': 1, 'reference_x': 1026.5, 'reference_y': 918.5}, {'pad': 64, 'row': 9, 'column': 0, 'reference_x': 1026.5, 'reference_y': 1003.5}]

class DataError(ValueError):
    pass

class MappingRequired(DataError):
    pass

@dataclass
class Recording:
    times: np.ndarray
    frame_ids: np.ndarray
    values: np.ndarray
    kind: str
    metadata: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    source_hash: str = ''
    channel_order: str = 'physical'
    demo: bool = False

    @property
    def present(self):
        return np.isfinite(self.values).any(axis=0)

    def delta(self, start=0, stop=40):
        if self.kind == 'delta':
            return (self.values.copy(), {'method': 'recorded_delta', 'reference': self.metadata.get('Reference Frame ID', [])})
        if not 0 <= start < stop <= len(self.times):
            raise DataError('The reference interval must be within the recording, with the start no later than the end.')
        segment = self.values[start:stop]
        count = np.isfinite(segment).sum(axis=0)
        if np.any(self.present & (count == 0)):
            raise DataError('A connected channel has no data in this reference interval. Select a different interval.')
        reference = np.divide(np.nansum(segment, axis=0), count, out=np.full(64, np.nan), where=count > 0)
        return (self.values - reference, {'method': 'mean_reference', 'rows_1based': [start + 1, stop], 'reference_V': [None if not np.isfinite(x) else float(x) for x in reference]})

def _meta_value(meta, key, default=''):
    return meta.get(key, [default])[0] if meta.get(key) else default

def load_csv(path, channel_order='auto'):
    path = Path(path)
    payload = path.read_bytes()
    try:
        text = payload.decode('utf-8-sig')
    except UnicodeDecodeError:
        try:
            text = payload.decode('gb18030')
        except UnicodeDecodeError as exc:
            raise DataError('Unrecognized CSV encoding. Save the file as UTF-8 CSV.') from exc
    rows = list(csv.reader(text.splitlines()))
    metadata = {}
    header = None
    for row_number, row in enumerate(rows):
        if not row or not any((cell.strip() for cell in row)):
            continue
        clean = [cell.strip() for cell in row]
        if 'frame_id' in clean and any((re.match('Pad\\d+', x, re.I) for x in clean)):
            header = clean
            begin = row_number + 1
            break
        metadata[clean[0]] = clean[1:]
    if header is None:
        raise DataError('No continuous-recording header found. Import a CSV containing frame_id and Pad*_delta_V or Pad*_value.')
    if len(set(header)) != len(header):
        raise DataError('Duplicate CSV column names prevent channel identification.')
    columns = {family: {} for family in ('delta', 'value', 'raw')}
    for index, name in enumerate(header):
        match = re.fullmatch('Pad0*(\\d+)(?:_R\\d+C\\d+)?_(delta_V|value|raw)', name, re.I)
        if match:
            pad = int(match[1])
            family = 'delta' if match[2].lower() == 'delta_v' else match[2].lower()
            if not 1 <= pad <= 64 or pad - 1 in columns[family]:
                raise DataError('CSV channel numbers are duplicated or outside 1–64.')
            columns[family][pad - 1] = index
    family = next((name for name in ('delta', 'value', 'raw') if columns[name]), None)
    if family is None:
        raise DataError('No supported PAD data columns found.')
    if channel_order == 'auto':
        if _meta_value(metadata, 'Layout').startswith('Palm64'):
            channel_order = 'physical'
        else:
            raise MappingRequired('The file has no palm mapping marker. Confirm the meaning of its PAD columns.')
    if channel_order not in ('physical', 'legacy_stream'):
        raise DataError('Unsupported channel mapping.')
    source_columns = columns[family]
    output_columns = {pad: src for pad, src in source_columns.items()}
    if channel_order == 'legacy_stream':
        output_columns = {physical: source_columns[wire] for physical in range(64) if (wire := ((7 - physical % 8) * 8 + physical // 8)) in source_columns}
    id_column = header.index('frame_id')
    time_column = header.index('time_s') if 'time_s' in header else None
    values = []
    times = []
    ids = []
    blank_cells = 0
    for row_number, row in enumerate(rows[begin:], begin + 1):
        if not row or not any((cell.strip() for cell in row)):
            continue
        if len(row) != len(header):
            raise DataError(f'Column count mismatch on row {row_number}; the recording may be incomplete or the file damaged.')
        try:
            frame = int(row[id_column])
            if frame < 0:
                raise ValueError
            timestamp = float(row[time_column]) if time_column is not None else 0.0
            if not np.isfinite(timestamp):
                raise ValueError
            data = np.full(64, np.nan)
            for pad, index in output_columns.items():
                cell = row[index].strip()
                if not cell or cell.lower() in ('nan', 'na'):
                    blank_cells += 1
                    continue
                value = float(cell)
                if not np.isfinite(value):
                    raise ValueError
                data[pad] = value
        except (ValueError, OverflowError) as exc:
            raise DataError(f'Invalid frame ID, timestamp, or value on row {row_number}.') from exc
        if not np.isfinite(data).any():
            raise DataError(f'All channels are missing on row {row_number}.')
        ids.append(frame)
        times.append(timestamp)
        values.append(data)
    if not values:
        raise DataError('The file contains no valid data frames.')
    ids = np.asarray(ids, dtype=np.int64)
    times = np.asarray(times, float)
    values = np.asarray(values, float)
    warnings = []
    if time_column is None:
        steps = np.diff(ids)
        steps = np.where(steps < 0, steps + 65536, steps)
        if np.any((steps <= 0) | (steps > 32768)):
            raise DataError('time_s is missing and frame IDs repeat or reset; a unique time axis cannot be recovered.')
        times = np.r_[0, np.cumsum(steps) * 0.025]
        warnings.append('No timestamps: time is estimated from frame IDs and the nominal 25 ms interval, not measured.')
    elif np.any(np.diff(times) < 0):
        raise DataError('time_s decreases. The file may combine separate recordings; import them separately.')
    elif np.any(np.diff(times) == 0):
        warnings.append('Duplicate host timestamps found; all frames are retained in file order.')
    if len(np.unique(ids)) != len(ids):
        warnings.append('Frame IDs repeat or wrap. Use record indices and timestamps to identify frames.')
    gaps = (np.diff(ids) - 1) % 65536
    if np.any(gaps):
        warnings.append(f'Detected {int(np.count_nonzero(gaps))} frame-ID discontinuities; no frames are filled or interpolated.')
    missing = 64 - len(output_columns)
    if missing:
        warnings.append(f'Only {64 - missing}/64 PADs are present; missing channels are gray, not zero-filled.')
    if blank_cells:
        warnings.append(f'{blank_cells} missing data points are shown in gray, not zero-filled.')
    if family == 'delta':
        kind = 'delta'
    else:
        unit = _meta_value(metadata, 'Unit').lower()
        raw_adc = family == 'raw' or unit in ('adc code', 'adc\u7801', 'code')
        if raw_adc:
            input_range = _meta_value(metadata, 'Input Range')
            match = re.search('(5|10)\\s*v', input_range, re.I)
            if not match:
                raise DataError('ADC data require a valid Input Range (±5 V or ±10 V) for voltage conversion.')
            values *= float(match[1]) / 32768
            if family == 'raw' and _meta_value(metadata, 'Signal Inverted').lower() == 'true':
                values *= -1
        elif unit not in ('v', 'voltage', '\u7535\u538b'):
            raise DataError('Processed values have no explicit Unit and cannot be identified as voltage. Import the original acquisition CSV.')
        kind = 'delta' if family == 'value' and _meta_value(metadata, 'Baseline Subtracted').lower() == 'true' else 'voltage'
        if kind == 'delta':
            warnings.append('Using baseline-subtracted voltage as ΔV without subtracting the baseline again.')
    return Recording(times, ids, values, kind, metadata, warnings, hashlib.sha256(payload).hexdigest(), channel_order, _meta_value(metadata, 'Synthetic').lower() == 'true')


def validate_sequences(sequence, y, trial_id):
    sequence = np.asarray(sequence, dtype=np.float32)
    y = np.asarray(y)
    trial_id = np.asarray(trial_id).astype(str)
    n = len(sequence)
    if not n or sequence.shape != (n, 200, 64):
        raise ValueError('Sequences must have shape (N, 200, 64), with N > 0')
    if not np.isfinite(sequence).all():
        raise ValueError('Sequences contain non-finite values')
    if y.shape != (n,) or not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y > 3)):
        raise ValueError('y must contain one integer class index (0-3) per trial')
    if trial_id.shape != (n,) or any(not t.strip() for t in trial_id) or len(set(trial_id)) != n:
        raise ValueError('trial_id must contain one unique, nonempty ID per trial')
    return sequence, y.astype(np.int64), trial_id


def load_sequences(paths):
    """Combine NPZ files in the supplied order; never normalize here."""
    batches = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if 'classes' in data and data['classes'].tolist() != CLASSES:
                raise ValueError(f'Class order mismatch in {path}')
            batches.append(validate_sequences(data['sequence'], data['y'], data['trial_id']))
    if not batches:
        raise ValueError('At least one input NPZ is required')
    return validate_sequences(*(np.concatenate([b[k] for b in batches]) for k in range(3)))


def extract_trial(path):
    """Extract the original move-to-release window without rectifying signed voltage."""
    path = Path(path)
    metadata = json.loads(path.read_text(encoding='utf-8'))
    recording = load_csv(path.parent / 'delta.csv')
    raw = load_csv(path.parent / 'raw.csv')
    if metadata.get('synthetic') or recording.demo or raw.demo:
        raise ValueError(f'Synthetic recordings cannot enter experimental evaluation: {path}')
    if len(recording.times) != metadata['frame_count'] or not np.isfinite(recording.values).all():
        raise ValueError(f'Incomplete trial: {path}')
    np.testing.assert_array_equal(recording.frame_ids, raw.frame_ids)
    np.testing.assert_allclose(recording.times, raw.times, atol=1e-10, rtol=0)
    np.testing.assert_allclose(recording.values, raw.values - np.array(metadata['reference_V']), atol=1e-10, rtol=0)
    start = next(e['time_s'] for e in metadata['stage_events'] if e['kind'] == 'move')
    end = next(e['time_s'] for e in metadata['stage_events'] if e['kind'] == 'release')
    if end - start < 4.98:
        raise ValueError(f'Trial has less than the required observation window: {path}')
    keep = (recording.times >= start) & (recording.times < min(end, start + 5))
    times = recording.times[keep] - start
    values = recording.values[keep]
    if len(times) <= 150 or times[0] >= .08 or times[-1] <= 4.9 or np.any(np.diff(times) < 0):
        raise ValueError(f'Insufficient or invalid timestamps in observation window: {path}')
    sequence = np.stack([np.interp(np.arange(200) * .025, times, values[:, c]) for c in range(64)], 1)
    quality = dict(window_samples=len(times), first_s=float(times[0]), last_s=float(times[-1]),
                   max_gap_ms=float(np.diff(times).max() * 1000),
                   duplicate_window_timestamps=int((np.diff(times) == 0).sum()),
                   parser_warnings='; '.join(recording.warnings))
    return metadata, sequence.astype(np.float32), quality


def prepare_manifest(manifest, trials_root):
    """Use an explicit trial list; do not silently select or reject trials by outcome."""
    with Path(manifest).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    sequences, labels, ids, quality = [], [], [], []
    for row in rows:
        path = Path(trials_root) / row['session_id'] / row['trial_id'] / 'trial.json'
        metadata, sequence, qc = extract_trial(path)
        if metadata['trial_id'] != row['trial_id'] or metadata['session_id'] != row['session_id']:
            raise ValueError(f'Trial identity mismatch: {path}')
        label = metadata['object_id']
        expected = row.get('object_id') or row.get('true')
        if expected and label != expected:
            raise ValueError(f'Trial label mismatch: {path}')
        sequences.append(sequence)
        labels.append(CLASSES.index(label))
        ids.append(metadata['trial_id'])
        quality.append(json.dumps(qc, sort_keys=True))
    sequence, y, trial_id = validate_sequences(sequences, np.asarray(labels, dtype=np.int64), ids)
    return sequence, y, trial_id, np.asarray(quality)


def fit_normalization(sequence, train_indices):
    """Fit 64 per-PAD statistics on the training partition only."""
    train = sequence[train_indices]
    if not len(train):
        raise ValueError('Training partition is empty')
    return train.mean((0, 1)), np.maximum(train.std((0, 1)), 1e-6)


def make_inputs(sequence, mean, std, mapping=PAD_MAPPING):
    """Return TCN (N,64,200) and spatial (N,200,2,10,9) CPU tensors."""
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    if mean.shape != (64,) or std.shape != (64,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Normalization requires 64 finite means and positive standard deviations')
    coordinates = [(p['pad'], p['row'], p['column']) for p in mapping]
    if len(coordinates) != 64 or sorted(p for p, _, _ in coordinates) != list(range(1, 65)):
        raise ValueError('PAD mapping must contain each PAD 1-64 exactly once')
    if len({(r, c) for _, r, c in coordinates}) != 64 or any(not (0 <= r < H and 0 <= c < W) for _, r, c in coordinates):
        raise ValueError('PAD mapping has duplicate or out-of-range grid coordinates')
    norm = (sequence - mean) / std
    grid = np.zeros((len(sequence), 200, 2, H, W), np.float32)
    for pad, row, column in coordinates:
        grid[:, :, 0, row, column] = norm[:, :, pad - 1]
        grid[:, :, 1, row, column] = 1
    return {'tcn': torch.from_numpy(norm.transpose(0, 2, 1).copy()), 'spatial': torch.from_numpy(grid)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--inputs', nargs='+', type=Path, help='Existing NPZ files, combined in this order')
    source.add_argument('--trial-manifest', type=Path, help='CSV containing session_id and trial_id')
    parser.add_argument('--trials-root', type=Path, help='Directory containing the session folders')
    parser.add_argument('--output', type=Path, required=True, help='New output NPZ, never overwritten')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; select a new filename')
    if args.output.suffix.lower() != '.npz':
        parser.error('Output filename must end in .npz')
    extras = {}
    if args.inputs:
        sequence, y, trial_id = load_sequences(args.inputs)
    else:
        if not args.trials_root:
            parser.error('--trials-root is required with --trial-manifest')
        sequence, y, trial_id, quality = prepare_manifest(args.trial_manifest, args.trials_root)
        extras['quality_json'] = quality
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, sequence=sequence, y=y, trial_id=trial_id,
                            classes=np.asarray(CLASSES), **extras)
    print(f'Saved {len(y)} trials to {args.output}', flush=True)


if __name__ == '__main__':
    main()
