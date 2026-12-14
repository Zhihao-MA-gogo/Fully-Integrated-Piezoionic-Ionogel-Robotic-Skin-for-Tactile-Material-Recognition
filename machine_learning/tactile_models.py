"""Frozen architecture definitions used by the tactile material recognition study.

Model class bodies retain the original architecture and state-dictionary keys.
Sources: spatial_models_20260921/train_spatial.py and
         tcn_evaluation_20260921/train_tcn.py.
Importing this module does not train, load data, or create output files.
"""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import confusion_matrix, f1_score

CLASSES = ['baseball', 'tennis_ball', 'soft_sponge_ball', 'silicone_ball']
H, W = 10, 9

class ConvLSTM(nn.Module):

    def __init__(self):
        super().__init__()
        self.gates = nn.Conv2d(10, 32, 3, padding=1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(8 * H * W, 24), nn.ReLU(), nn.Dropout(0.2), nn.Linear(24, 4))
        with torch.no_grad():
            self.gates.bias[8:16].fill_(1)

    def forward(self, x):
        h = x.new_zeros((len(x), 8, H, W))
        c = torch.zeros_like(h)
        total = torch.zeros_like(h)
        for frame in x.unbind(1):
            i, f, o, g = self.gates(torch.cat((frame, h), 1)).chunk(4, 1)
            c = f.sigmoid() * c + i.sigmoid() * g.tanh()
            h = o.sigmoid() * c.tanh()
            total = total + h
        return self.head(total / x.shape[1])

class CNN3D(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv3d(2, 8, 3, padding=1, stride=(2, 1, 1)), nn.ReLU(), nn.Dropout(0.2), nn.Conv3d(8, 12, 3, padding=1, stride=(2, 1, 1)), nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(12 * H * W, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 4))

    def forward(self, x):
        return self.head(self.encoder(x.transpose(1, 2)).mean(2))

class Block(nn.Module):

    def __init__(self, width, dilation):
        super().__init__()
        self.left = 2 * dilation
        self.c1 = nn.Conv1d(width, width, 3, dilation=dilation)
        self.c2 = nn.Conv1d(width, width, 3, dilation=dilation)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        v = self.drop(F.relu(self.c1(F.pad(x, (self.left, 0)))))
        v = self.drop(F.relu(self.c2(F.pad(v, (self.left, 0)))))
        return F.relu((x + v) / 2 ** 0.5)

class SmallTCN(nn.Module):

    def __init__(self):
        super().__init__()
        self.project = nn.Conv1d(64, 24, 1)
        self.blocks = nn.Sequential(*[Block(24, d) for d in [1, 2, 4, 8, 16, 32]])
        self.head = nn.Linear(24, 4)

    def encode(self, x):
        return self.blocks(F.relu(self.project(x)))

    def forward(self, x):
        return self.head(self.encode(x).mean(-1))

MODELS = {'convlstm': ConvLSTM, 'cnn3d': CNN3D, 'tcn': SmallTCN}


def configure_threads(threads=2):
    """Match the original CPU execution settings at a command-line entry point."""
    if threads < 1:
        raise ValueError('threads must be positive')
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # A host process may already have configured inter-op execution.


@torch.no_grad()
def predict(model, x):
    """Return CPU probabilities in the original batch size of 16."""
    if len(x) == 0:
        raise ValueError('No samples to predict')
    model.eval()
    return torch.cat([model(batch).softmax(1) for batch in x.split(16)]).cpu().numpy()


def metrics(y, probability):
    y = np.asarray(y)
    probability = np.asarray(probability)
    if probability.shape != (len(y), len(CLASSES)) or not len(y):
        raise ValueError('Expected nonempty N-by-4 class probabilities')
    if not np.isfinite(probability).all():
        raise ValueError('Non-finite model probabilities')
    np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-6, rtol=1e-5)
    predicted = probability.argmax(axis=1)
    cm = confusion_matrix(y, predicted, labels=range(4))
    return {
        'n': len(y), 'correct': int((predicted == y).sum()),
        'accuracy': float((predicted == y).mean()),
        'macro_f1': float(f1_score(y, predicted, labels=range(4), average='macro', zero_division=0)),
        'confusion_matrix': cm.tolist(),
        'per_class_recall': (cm.diagonal() / np.maximum(cm.sum(axis=1), 1)).tolist(),
    }


def fresh_output_directory(path):
    """Use a new or empty directory so existing analyses are never overwritten."""
    path = Path(path).expanduser().resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'Output directory must be new or empty: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty result table')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
