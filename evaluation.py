from __future__ import annotations

from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import f1_score
import json
import numpy as np


def post_adaptation_mask(indices, original_labels, cfg):
    transitions = np.flatnonzero(original_labels[1:] != original_labels[:-1]) + 1
    pos = np.searchsorted(transitions, indices, side='right') - 1
    last = np.full(len(indices), -1, np.int64)
    known = pos >= 0
    last[known] = transitions[pos[known]]
    return ~known | ((indices - last) * 1000 / cfg.fs >= cfg.adaptation_ms), last



def calculate_metrics(y, pred, cfg):
    if len(y) == 0:
        return dict(accuracy=np.nan, balanced_accuracy=np.nan, macro_f1=np.nan,
                    cohen_kappa=np.nan, movement_accuracy=np.nan, targets=0, class_count=0)
    movement = y != 0
    return dict(accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, average='macro', labels=range(cfg.classes), zero_division=0)),
                cohen_kappa=float(cohen_kappa_score(y, pred)),
                movement_accuracy=float(accuracy_score(y[movement], pred[movement])) if movement.any() else np.nan,
                targets=len(y), class_count=len(np.unique(y)))



def flatten_predictions(model, data, batch):
    prob = model.predict(data['inputs'], batch_size=batch, verbose=0)
    valid = data['mask'].astype(bool)
    return dict(probabilities=prob[valid], true=data['y'][valid], index=data['index'][valid],
                pure_window_mask=data['pure'][valid])



def evaluate_arrays(arrays, labels, cfg):
    y, idx, prob = arrays['true'], arrays['index'], arrays['probabilities']
    if not np.array_equal(y, labels[idx]): raise AssertionError('Label/indice disallineati')
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(-1), 1, atol=1e-5):
        raise AssertionError('Probabilita non valide')
    pred = prob.argmax(-1)
    keep, last = post_adaptation_mask(idx, labels, cfg)
    pure = arrays['pure_window_mask']
    masks = dict(course_pure=pure, continuous=np.ones(len(y), bool),
                 continuous_post300=keep, course_pure_post300=pure & keep)
    rows = []
    for name, mask in masks.items():
        rows.append(dict(protocol=name, **calculate_metrics(y[mask], pred[mask], cfg),
                         coverage=float(mask.mean()), classes=json.dumps(np.unique(y[mask]).tolist())))
    arrays.update(pred=pred, post_adaptation_mask=keep, last_transition_index=last,
                  fs=np.asarray(cfg.fs), hop=np.asarray(cfg.hop), class_values=np.arange(cfg.classes))
    return rows
