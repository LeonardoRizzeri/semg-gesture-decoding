from __future__ import annotations

from dataset import write_json
from evaluation import calculate_metrics
from evaluation import evaluate_arrays
from evaluation import flatten_predictions
from models import build_model
from windows import make_data
import gc
import numpy as np
import pandas as pd
import time


def train_candidate(variant, runs, labels, folder, cfg, smoke=False):
    import tensorflow as tf
    folder.mkdir(parents=True, exist_ok=True)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(cfg.seed)
    tr, va = make_data(runs, 'train', variant, cfg), make_data(runs, 'val', variant, cfg)
    batch = cfg.batch_cnn if variant == 'cnn_envelope' else cfg.batch_sequence
    if smoke:
        # Test tecnico: pochi batch, mai presentato come esperimento scientifico.
        for d in (tr, va):
            size = min(len(d['y']), batch * 2)
            d['inputs'] = {k: v[:size] for k, v in d['inputs'].items()}
            for k in ('y', 'mask', 'index', 'pure'): d[k] = d[k][:size]
    clean_y = np.concatenate([r['y'][r['pure']] if variant == 'cnn_envelope' else r['y']
                              for r in runs if r['split'] == 'train' and r['copy_id'] == 0])
    counts = np.bincount(clean_y, minlength=cfg.classes)
    if np.any(counts == 0): raise ValueError('Classe assente nel training')
    weights = len(clean_y) / (cfg.classes * counts)
    train_weights = tr['mask'] * weights[tr['y']]
    train_weights *= tr['mask'].size / tr['mask'].sum()
    val_weights = va['mask'] * weights[va['y']]
    val_weights *= va['mask'].size / va['mask'].sum()
    model = build_model(variant, cfg)
    model.summary(print_fn=lambda text: None)
    summary_lines = []
    model.summary(print_fn=summary_lines.append)
    (folder / 'architecture.txt').write_text('\n'.join(summary_lines), encoding='utf-8')
    (folder / 'architecture.json').write_text(model.to_json(), encoding='utf-8')

    class ExactValidation(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs if logs is not None else {}
            p = flatten_predictions(self.model, va, batch)
            pure = p['pure_window_mask']
            if not pure.any(): raise ValueError('Validation senza finestre pure')
            report = calculate_metrics(p['true'][pure], p['probabilities'][pure].argmax(-1), cfg)
            logs['val_balanced_accuracy'] = report['balanced_accuracy']
            logs['val_macro_f1'] = report['macro_f1']
            print(f" - validation BA (finestre pure): {logs['val_balanced_accuracy']:.4f}")

    callbacks = [ExactValidation(),
                 tf.keras.callbacks.ModelCheckpoint(str(folder / 'best.keras'), monitor='val_balanced_accuracy',
                                                    mode='max', save_best_only=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor='val_balanced_accuracy', mode='max',
                                                    factor=.5, patience=4, min_lr=1e-5),
                 tf.keras.callbacks.EarlyStopping(monitor='val_balanced_accuracy', mode='max',
                                                 patience=cfg.patience),
                 tf.keras.callbacks.CSVLogger(str(folder / 'history.csv')),
                 tf.keras.callbacks.TerminateOnNaN()]
    started = time.perf_counter()
    model.fit(tr['inputs'], tr['y'], sample_weight=train_weights,
              validation_data=(va['inputs'], va['y'], val_weights),
              epochs=1 if smoke else cfg.epochs, batch_size=batch, callbacks=callbacks, verbose=2)
    model = tf.keras.models.load_model(folder / 'best.keras', compile=False)
    arrays = flatten_predictions(model, va, batch)
    rows = evaluate_arrays(arrays, labels, cfg)
    np.savez_compressed(folder / 'validation_predictions.npz', **arrays)
    pd.DataFrame(rows).to_csv(folder / 'validation_metrics.csv', index=False)
    primary = next(row for row in rows if row['protocol'] == 'course_pure')
    result = dict(variant=variant, val_balanced_accuracy=primary['balanced_accuracy'],
                  val_macro_f1=primary['macro_f1'], parameters=model.count_params(),
                  training_seconds=time.perf_counter() - started, smoke_only=smoke)
    write_json(folder / 'training_done.json', result)
    del model, tr, va
    gc.collect()
    return result
