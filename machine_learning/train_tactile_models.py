"""Train the original ConvLSTM, 3D-CNN and TCN with trial-level partitions.

The default protocol uses the archived 419-trial development set in its original
order: 329 training, 80 validation, and 10 internal test trials. An explicit
split manifest can be supplied instead. Independent 126-trial evaluation data
must not be included in these inputs. Test inference starts only after every
requested model/seed has been frozen; selection uses validation results only.
"""
import argparse
import copy
import csv
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from tactile_models import (CLASSES, MODELS, configure_threads, predict, metrics,
                            fresh_output_directory, write_csv, write_json)
from prepare_tactile_data import load_sequences, fit_normalization, make_inputs, PAD_MAPPING


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_trials(y, trial_id, manifest=None):
    parts = {'train': [], 'validation': [], 'test': []}
    if manifest:
        positions = {str(t): i for i, t in enumerate(trial_id)}
        with Path(manifest).open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row['partition'] not in parts or row['trial_id'] not in positions:
                    raise ValueError('Split manifest contains an unknown partition or trial')
                i = positions[row['trial_id']]
                if row.get('object_id') and row['object_id'] != CLASSES[y[i]]:
                    raise ValueError('Class label mismatch in split manifest')
                parts[row['partition']].append(i)
    else:
        if len(y) != 419:
            raise ValueError('Default split requires 419 trials; otherwise supply --split-manifest')
        rng = np.random.default_rng(20260922)
        for c, n_test in enumerate([3, 3, 2, 2]):
            indices = rng.permutation(np.flatnonzero(y == c))
            parts['test'].extend(indices[:n_test])
            parts['validation'].extend(indices[n_test:n_test + 20])
            parts['train'].extend(indices[n_test + 20:])
    parts = {k: np.asarray(v, dtype=np.int64) for k, v in parts.items()}
    joined = np.concatenate(list(parts.values()))
    if len(joined) != len(y) or sorted(joined.tolist()) != list(range(len(y))):
        raise ValueError('Split must assign every trial exactly once, with no overlap')
    for name, indices in parts.items():
        if set(y[indices].tolist()) != set(range(4)):
            raise ValueError(f'All four classes must occur in the {name} partition')
    return parts


def train_run(name, seed, x, y, parts, max_epochs):
    tr, va = parts['train'], parts['validation']
    train_x, val_x = x[tr], x[va]
    target = torch.from_numpy(y)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MODELS[name]()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    generator = torch.Generator().manual_seed(seed)
    best_score, best_loss, best_epoch = -1., float('inf'), 0
    history = []
    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.
        for indices in torch.randperm(len(tr), generator=generator).split(16):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x[indices])
            loss = F.cross_entropy(logits, target[tr][indices])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total += loss.item() * len(indices)
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(batch) for batch in val_x.split(16)])
            val_loss = float(F.cross_entropy(logits, target[va]))
            score = float(f1_score(y[va], logits.argmax(1).numpy(), labels=range(4),
                                   average='macro', zero_division=0))
        if not np.isfinite(val_loss):
            raise ValueError('Non-finite validation loss')
        if score > best_score + 1e-12 or (abs(score - best_score) < 1e-12 and val_loss < best_loss - 1e-4):
            best_score, best_loss, best_epoch = score, val_loss, epoch
            best = copy.deepcopy(model.state_dict())
        history.append(dict(model=name, seed=seed, epoch=epoch, train_loss=total / len(tr),
                            validation_loss=val_loss, validation_macro_f1=score))
        if epoch == 1 or epoch % 10 == 0:
            print(f'{name} seed={seed} epoch={epoch} validation_F1={score:.4f} best_epoch={best_epoch}', flush=True)
        if epoch - best_epoch >= 20:
            break
    model.load_state_dict(best)
    run = dict(model=name, seed=seed, best_epoch=best_epoch, stopped_epoch=epoch,
               parameters=sum(p.numel() for p in model.parameters()), validation_loss=best_loss,
               validation=metrics(y[va], predict(model, val_x)),
               train=metrics(y[tr], predict(model, train_x)), seconds=time.time() - start)
    return best, run, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', type=Path, required=True)
    parser.add_argument('--split-manifest', type=Path, help='CSV: partition, trial_id, optional object_id')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    parser.add_argument('--max-epochs', type=int, default=120, help='Original protocol: 120')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.max_epochs < 1 or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error('Use positive max-epochs and seeds in [0, 2**32)')
    if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Models and seeds must not repeat')
    configure_threads(args.threads)
    sequence, y, trial_id = load_sequences(args.inputs)
    parts = split_trials(y, trial_id, args.split_manifest)
    mean, std = fit_normalization(sequence, parts['train'])
    inputs = make_inputs(sequence, mean, std)
    out = fresh_output_directory(args.output_dir)
    write_csv(out / 'split_manifest.csv', [dict(partition=k, trial_id=str(trial_id[i]), object_id=CLASSES[y[i]])
                                         for k, indices in parts.items() for i in indices])
    split_hash = digest(out / 'split_manifest.csv')
    np.savez_compressed(out / 'preprocessing.npz', mean=mean, std=std, trial_id=trial_id, y=y, **parts)
    sources = [*args.inputs] + ([args.split_manifest] if args.split_manifest else [])
    sources += [Path(__file__), Path(__file__).with_name('tactile_models.py'), Path(__file__).with_name('prepare_tactile_data.py')]
    hashes = {str(p.resolve()): digest(p) for p in sources}
    write_json(out / 'source_hashes.json', hashes)
    write_json(out / 'protocol.json', dict(classes=CLASSES, models=args.models, seeds=args.seeds,
               max_epochs=args.max_epochs, patience=20, batch_size=16, learning_rate=.001,
               weight_decay=.001, clip_norm=1, split_seed=None if args.split_manifest else 20260922,
               split_counts={k: len(v) for k, v in parts.items()}, threads=args.threads,
               test_role='Internal holdout; not the independent 126-trial evaluation'))
    runs, history = [], []
    for name in args.models:
        x = inputs['tcn' if name == 'tcn' else 'spatial']
        for seed in args.seeds:
            state, run, run_history = train_run(name, seed, x, y, parts, args.max_epochs)
            torch.save(dict(state_dict=state, mean=torch.from_numpy(mean), std=torch.from_numpy(std),
                            classes=CLASSES, pad_mapping=PAD_MAPPING, run=run, history=run_history,
                            split_sha256=split_hash, training_trial_ids=trial_id[parts['train']].tolist(),
                            development_trial_ids=trial_id.tolist()), out / f'{name}_seed{seed}.pt')
            runs.append(run)
            history.extend(run_history)
            write_csv(out / 'training_history.csv', history)
            write_json(out / 'training_runs.json', runs)
            print(f'Frozen {name}, seed {seed}', flush=True)
    # All requested runs are frozen before the first internal test prediction.
    predictions, groups = [], []
    te = parts['test']
    for name in args.models:
        x = inputs['tcn' if name == 'tcn' else 'spatial']
        selected_runs = [r for r in runs if r['model'] == name]
        selected_seed = sorted(selected_runs, key=lambda r: (-r['validation']['macro_f1'], r['validation_loss'], r['seed']))[0]['seed']
        probabilities = []
        for run in selected_runs:
            ck = torch.load(out / f"{name}_seed{run['seed']}.pt", map_location='cpu', weights_only=True)
            model = MODELS[name]()
            model.load_state_dict(ck['state_dict'], strict=True)
            probability = predict(model, x[te])
            run['test'] = metrics(y[te], probability)
            probabilities.append(probability)
            for i, p in zip(te, probability):
                predictions.append(dict(model=name, seed=run['seed'], trial_id=str(trial_id[i]),
                    true=CLASSES[y[i]], predicted=CLASSES[int(p.argmax())],
                    **{f'p_{c}': float(v) for c, v in zip(CLASSES, p)}))
        groups.append(dict(model=name, selected_seed=selected_seed,
            selected_test=next(r['test'] for r in selected_runs if r['seed'] == selected_seed),
            seed_mean_accuracy=float(np.mean([r['test']['accuracy'] for r in selected_runs])),
            ensemble_test=metrics(y[te], np.mean(probabilities, 0))))
    write_csv(out / 'predictions.csv', predictions)
    write_json(out / 'results.json', dict(classes=CLASSES, n=len(y), runs=runs, groups=groups,
               split_counts={k: len(v) for k, v in parts.items()},
               limitations=['Internal random trial holdout with previously inspected data',
                            'Class/session/time-block confounding',
                            'Small internal test set; independent evaluation is separate']))
    for path, checksum in hashes.items():
        if digest(path) != checksum:
            raise RuntimeError(f'Input changed during training: {path}')
    print(f'Completed training and internal test evaluation: {out}', flush=True)


if __name__ == '__main__':
    main()
