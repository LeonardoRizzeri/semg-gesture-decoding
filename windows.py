from __future__ import annotations

from numpy.lib.stride_tricks import sliding_window_view
import numpy as np
import pandas as pd


def make_data(runs, split, variant, cfg):
    chosen = [r for r in runs if r['split'] == split]
    if variant == 'cnn_envelope':
        data = dict(inputs={'envelope_window': np.concatenate([r['windows'] for r in chosen])},
                    y=np.concatenate([r['y'] for r in chosen]),
                    index=np.concatenate([r['index'] for r in chosen]),
                    pure=np.concatenate([r['pure'] for r in chosen]))
        # Scarta fisicamente le finestre miste: peso zero non le escluderebbe
        # dalle statistiche di BatchNormalization durante il training.
        if split == 'train':
            keep = data['pure']
            data['inputs'] = {k: v[keep] for k, v in data['inputs'].items()}
            for key in ('y', 'index', 'pure'): data[key] = data[key][keep]
        data['mask'] = np.ones(len(data['y']), np.float32)
    else:
        specs, envs, ys, indices, masks, pures = [], [], [], [], [], []
        total = cfg.context_frames + cfg.block_frames
        for r in chosen:
            for start in range(0, len(r['y']), cfg.block_frames):
                end = min(start + cfg.block_frames, len(r['y']))
                left = max(0, start - cfg.context_frames)
                length, offset = end - left, start - left
                sp = np.zeros((total,) + r['spec'].shape[1:], np.float32)
                en = np.zeros((total, cfg.channels), np.float32)
                y = np.zeros(total, np.int32)
                idx = np.full(total, -1, np.int64)
                mask, pure = np.zeros(total, np.float32), np.zeros(total, bool)
                sp[:length], en[:length], y[:length] = r['spec'][left:end], r['env_frame'][left:end], r['y'][left:end]
                idx[offset:length] = r['index'][start:end]
                pure[offset:length] = r['pure'][start:end]
                mask[offset:length] = 1
                specs.append(sp); envs.append(en); ys.append(y); indices.append(idx); masks.append(mask); pures.append(pure)
        inputs = {'stft_sequence': np.stack(specs)}
        if variant == 'fusion': inputs['envelope_sequence'] = np.stack(envs)
        data = dict(inputs=inputs, y=np.stack(ys), index=np.stack(indices), mask=np.stack(masks), pure=np.stack(pures))
    valid = data['mask'].astype(bool)
    if not valid.any(): raise ValueError(f'Zero target validi in {split}/{variant}')
    if split != 'train':
        ids = data['index'][valid]
        if np.any(np.diff(ids) <= 0): raise AssertionError('Target valutati non unici/in ordine')
    return data



def validate_course_grid(runs, labels, rep, cfg):
    """Verifica contro la definizione originale, indipendente dai blocchi rete."""
    starts = np.arange(0, len(labels) - cfg.window + 1, cfg.hop)
    y_windows = sliding_window_view(labels, cfg.window)[starts]
    r_windows = sliding_window_view(rep, cfg.window)[starts]
    pure = (y_windows == y_windows[:, :1]).all(1) & (r_windows == r_windows[:, :1]).all(1)
    for split in ('train', 'val', 'test'):
        expected = starts[pure & np.isin(r_windows[:, 0], getattr(cfg, f'{split}_reps'))] + cfg.window - 1
        actual = np.concatenate([r['index'][r['pure']] for r in runs if r['split'] == split and r['copy_id'] == 0])
        if not np.array_equal(actual, expected): raise AssertionError(f'Benchmark {split} diverso dallo starter')



def inspect_data(emg, label, rep, folder, cfg):
    """Controlli EDA del corso: distribuzione classi, scale, zeri, metadati."""
    counts = []
    for split in ('train', 'val', 'test'):
        mask = np.isin(rep, getattr(cfg, f'{split}_reps'))
        for c in range(cfg.classes):
            counts.append(dict(split=split, class_label=c, samples=int(np.sum(mask & (label == c)))))
    pd.DataFrame(counts).to_csv(folder / 'class_distribution.csv', index=False)
    train = emg[np.isin(rep, cfg.train_reps)]
    pd.DataFrame(dict(channel=np.arange(cfg.channels), train_mean=train.mean(0), train_std=train.std(0),
                      train_min=train.min(0), train_max=train.max(0),
                      train_zero_fraction=np.mean(train == 0, axis=0))).to_csv(folder / 'signal_audit.csv', index=False)
    if np.any(train.std(0) < 1e-8): raise ValueError('Canale EMG costante nel training')
