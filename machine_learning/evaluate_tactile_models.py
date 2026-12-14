"""Evaluate frozen tactile classifiers without fitting or selecting on test data.

Supply independent NPZ data and existing checkpoint files explicitly. Checkpoint
class order, normalization, and spatial mapping are used unchanged. This script
never trains a model. Model weights and experimental data are not bundled.
"""
import argparse
import hashlib
from pathlib import Path
import torch
from tactile_models import (CLASSES, MODELS, configure_threads, predict, metrics,
                            fresh_output_directory, write_csv, write_json)
from prepare_tactile_data import load_sequences, make_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', type=Path, required=True)
    parser.add_argument('--checkpoints', nargs='+', required=True,
                        help='One or more MODEL=PATH items, e.g. cnn3d=weights/cnn3d_seed33.pt')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    checkpoints = {}
    for item in args.checkpoints:
        name, separator, path = item.partition('=')
        if not separator or name not in MODELS or not path or name in checkpoints:
            parser.error('Each checkpoint must be a unique supported MODEL=PATH item')
        checkpoints[name] = Path(path)
    configure_threads(args.threads)
    sequence, y, trial_id = load_sequences(args.inputs)
    out = fresh_output_directory(args.output_dir)
    sources = [*args.inputs, *checkpoints.values(), Path(__file__),
               Path(__file__).with_name('tactile_models.py'), Path(__file__).with_name('prepare_tactile_data.py')]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    write_json(out / 'source_hashes.json', hashes)
    predictions, results = [], {}
    for name, path in checkpoints.items():
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck['classes'] != CLASSES or ck['run']['model'] != name:
            raise ValueError(f'Checkpoint model/class mismatch: {path}')
        if set(trial_id) & set(ck.get('development_trial_ids', ck.get('training_trial_ids', []))):
            raise ValueError('Evaluation trials overlap the checkpoint development/training set')
        inputs = make_inputs(sequence, ck['mean'], ck['std'], ck['pad_mapping'])
        model = MODELS[name]()
        model.load_state_dict(ck['state_dict'], strict=True)
        probability = predict(model, inputs['tcn' if name == 'tcn' else 'spatial'])
        results[name] = dict(seed=ck['run']['seed'], **metrics(y, probability))
        for tid, target, p in zip(trial_id, y, probability):
            predictions.append(dict(model=name, seed=ck['run']['seed'], trial_id=str(tid),
                true=CLASSES[target], predicted=CLASSES[int(p.argmax())],
                **{f'p_{c}': float(v) for c, v in zip(CLASSES, p)}))
        print(f"{name}: {results[name]['correct']}/{len(y)} correct ({results[name]['accuracy']:.4%})", flush=True)
    write_csv(out / 'predictions.csv', predictions)
    write_json(out / 'results.json', dict(classes=CLASSES, n=len(y), models=results))
    for path, checksum in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != checksum:
            raise RuntimeError(f'Input changed during evaluation: {path}')
    print(f'Saved evaluation to {out}', flush=True)


if __name__ == '__main__':
    main()
