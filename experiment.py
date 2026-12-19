from __future__ import annotations

from dataclasses import asdict
from dataset import discover_data
from dataset import load_subject
from dataset import sha256
from dataset import write_json
from evaluation import evaluate_arrays
from evaluation import flatten_predictions
from pathlib import Path
from plots import plot_results
from preprocessing import add_features
from preprocessing import fit_signal_scaler
from preprocessing import prepare_runs
from sklearn.metrics import classification_report
from training import train_candidate
from windows import inspect_data
from windows import make_data
from windows import validate_course_grid
import gc
import hashlib
import json
import numpy as np
import pandas as pd
import sys
import time
import zipfile


def run_experiment(args, cfg, augment=None):
    import tensorflow as tf
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    variants = ['fusion', 'cnn_envelope'] + (['spectral'] if args.spectral_ablation else [])
    if args.smoke: print('SMOKE TEST TECNICO: risultati non utilizzabili per confronti scientifici.')
    source = Path(args.data)
    files = discover_data(source, output / '_data')
    subjects = sorted(files) if args.subjects == 'all' else [int(s) for s in args.subjects.split(',')]
    if not subjects or any(s not in files for s in subjects): raise ValueError('Soggetti richiesti assenti')
    if cfg.augmentation_copies and augment is None:
        raise ValueError("Pass an augmentation function or set augmentation_copies=0")
    captured = {p.stem: p.read_text(encoding='utf-8') for p in sorted(Path(__file__).parent.glob('*.py'))
                if p.name != 'verify_results.py'}
    implementation = "\n\n".join(captured[k] for k in sorted(captured))
    implementation_hash = hashlib.sha256(implementation.encode("utf-8")).hexdigest() if captured else None
    augmentation_hash = hashlib.sha256(captured.get("augmentation", "").encode("utf-8")).hexdigest() if augment else None
    manifest = dict(config=asdict(cfg), subjects=subjects, variants=variants, smoke_only=args.smoke,
                    input_sha256={str(s): sha256(files[s]) for s in subjects},
                    augmentation_sha256=augmentation_hash, implementation_sha256=implementation_hash,
                    primary_protocol='course_pure', selection='mean validation balanced accuracy across subjects',
                    tensorflow=tf.__version__, python=sys.version,
                    causal=cfg.filter_mode == 'causal', no_ema=True)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        for key in ('config', 'subjects', 'variants', 'smoke_only', 'input_sha256', 'augmentation_sha256', 'implementation_sha256'):
            if json.loads(json.dumps(manifest[key])) != old[key]:
                raise ValueError(f'Configurazione diversa ({key}): usare una nuova cartella output')
        if args.stage in ('all', 'train') and not args.resume:
            raise FileExistsError('Output esistente: usare --resume o una nuova cartella')
    else:
        if args.stage == 'evaluate': raise FileNotFoundError('Eseguire prima il training')
        write_json(manifest_path, manifest)
        if captured:
            (output / "implementation.txt").write_text(implementation, encoding="utf-8")
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError): pass
    for device in tf.config.list_physical_devices('GPU'):
        try: tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError: pass
    print('GPU:', tf.config.list_physical_devices('GPU'))
    validation_records = []
    if args.stage in ('train', 'all'):
        for s in subjects:
            folder = output / f'S{s}'
            folder.mkdir(exist_ok=True)
            emg, labels, rep = load_subject(files[s], cfg)
            inspect_data(emg, labels, rep, folder, cfg)
            runs = prepare_runs(emg, labels, rep, cfg, augment)
            validate_course_grid(runs, labels, rep, cfg)
            scaler = fit_signal_scaler(runs)
            runs = add_features(runs, scaler, cfg)
            np.savez_compressed(folder / 'normalization.npz', **scaler)
            for variant in variants:
                destination = folder / variant
                done = destination / 'training_done.json'
                if args.resume and done.exists():
                    record = json.loads(done.read_text(encoding='utf-8'))
                else:
                    print(f'\nS{s} - {variant}: training e selezione checkpoint su validation')
                    record = train_candidate(variant, runs, labels, destination, cfg, smoke=args.smoke)
                validation_records.append(dict(subject=s, **record))
            del runs, emg
            gc.collect()
        table = pd.DataFrame(validation_records)
        table.to_csv(output / 'validation_selection.csv', index=False)
        # Spectral-only e' una ablation diagnostica, non scarta il contributo envelope.
        eligible = table[table.variant.isin(['fusion', 'cnn_envelope'])]
        ranking = eligible.groupby('variant').agg(score=('val_balanced_accuracy', 'mean'),
                                                 parameters=('parameters', 'mean')).sort_values(
                                                     ['score', 'parameters'], ascending=[False, True])
        selection = dict(selected_variant=ranking.index[0], validation_ranking=ranking.reset_index().to_dict('records'),
                         criterion='mean validation balanced accuracy on course_pure',
                         selection_before_test=True, smoke_only=args.smoke)
        write_json(output / 'selection.json', selection)
        print('\nSelezione sulla sola validation:', selection['selected_variant'])
    if args.stage in ('evaluate', 'all'):
        selection = json.loads((output / 'selection.json').read_text(encoding='utf-8'))
        metric_records = []
        for s in subjects:
            folder = output / f'S{s}'
            emg, labels, rep = load_subject(files[s], cfg)
            with np.load(folder / 'normalization.npz') as saved: scaler = dict(saved)
            # Nessuna augmentation nel test, anche se attivata nel training.
            runs = prepare_runs(emg, labels, rep, cfg)
            runs = add_features(runs, scaler, cfg, fit=False)
            for variant in variants:
                destination = folder / variant
                done = destination / 'test_metrics.csv'
                if done.exists():
                    rows = pd.read_csv(done).to_dict('records')
                else:
                    tf.keras.backend.clear_session()
                    model = tf.keras.models.load_model(destination / 'best.keras', compile=False)
                    te = make_data(runs, 'test', variant, cfg)
                    batch = cfg.batch_cnn if variant == 'cnn_envelope' else cfg.batch_sequence
                    start = time.perf_counter()
                    arrays = flatten_predictions(model, te, batch)
                    seconds = time.perf_counter() - start
                    rows = evaluate_arrays(arrays, labels, cfg)
                    np.savez_compressed(destination / 'test_predictions.npz', **arrays)
                    pd.DataFrame(rows).to_csv(done, index=False)
                    pure = arrays['pure_window_mask']
                    report = classification_report(arrays['true'][pure], arrays['pred'][pure],
                                                   labels=range(cfg.classes), output_dict=True, zero_division=0)
                    write_json(destination / 'class_report.json', report)
                    supports = []
                    masks = dict(course_pure=pure, continuous=np.ones(len(pure), bool),
                                 continuous_post300=arrays['post_adaptation_mask'],
                                 course_pure_post300=pure & arrays['post_adaptation_mask'])
                    full_counts = np.bincount(arrays['true'], minlength=cfg.classes)
                    for protocol, mask in masks.items():
                        counts = np.bincount(arrays['true'][mask], minlength=cfg.classes)
                        for c in range(cfg.classes):
                            supports.append(dict(protocol=protocol, class_label=c, targets=int(counts[c]),
                                                 continuous_targets=int(full_counts[c]),
                                                 coverage=counts[c] / full_counts[c] if full_counts[c] else np.nan))
                    pd.DataFrame(supports).to_csv(destination / 'class_support.csv', index=False)
                    write_json(destination / 'inference_info.json', dict(seconds=seconds,
                               targets=len(arrays['true']), batch_size=batch,
                               ms_per_target_batch=seconds * 1000 / len(arrays['true']),
                               note='Throughput batch incluse copie contesto; NON latenza online misurata'))
                    del model, te
                metric_records.extend(dict(subject=s, variant=variant,
                                           selected=variant == selection['selected_variant'], **r) for r in rows)
            del runs, emg
            gc.collect()
        metrics = pd.DataFrame(metric_records)
        metrics.to_csv(output / 'metrics.csv', index=False)
        plot_results(output, metrics, cfg)
        selected = metrics[(metrics.selected) & (metrics.protocol == 'course_pure')]
        print('\nRISULTATO SELEZIONATO:', selection['selected_variant'])
        print(selected[['subject', 'accuracy', 'balanced_accuracy', 'macro_f1']].to_string(index=False))
        print('Media balanced accuracy:', selected.balanced_accuracy.mean())
    if args.zip:
        archive_path = output.parent / f'{output.name}.zip'
        # Dataset escluso: risultati + modelli + script, nessuna perdita di artefatti.
        with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as z:
            for p in output.rglob('*'):
                if p.is_file() and '_data' not in p.relative_to(output).parts:
                    z.write(p, p.relative_to(output))
        print('Archivio pronto:', archive_path)


    return output
