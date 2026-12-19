from __future__ import annotations

from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter
from scipy.signal import get_window
from scipy.signal import sosfilt
from scipy.signal import sosfilt_zi
from scipy.signal import sosfiltfilt
import numpy as np


def run_bounds(rep):
    return np.r_[0, np.flatnonzero(np.diff(rep)) + 1, len(rep)]



def preprocess_emg(emg, cfg):
    """Pipeline del compagno su UN SOLO tratto contiguo, mai fra split diversi.

    HP Butterworth 1 Hz ordine 3 -> abs -> LP Butterworth 5 Hz ordine 4.
    Default: sosfilt (causale), anziche sosfiltfilt; cutoff e ordini invariati.
    Ritorna anche HP prima della rettifica, per non distruggere lo spettro STFT.
    """
    hp = butter(3, 1, btype='highpass', fs=cfg.fs, output='sos')
    lp = butter(4, 5, btype='lowpass', fs=cfg.fs, output='sos')
    if cfg.filter_mode == 'offline_zero_phase':
        high = sosfiltfilt(hp, emg, axis=0)
        envelope = sosfiltfilt(lp, np.abs(high), axis=0)
    elif cfg.filter_mode == 'causal':
        zi = sosfilt_zi(hp)[:, :, None] * emg[0][None, None, :]
        high, _ = sosfilt(hp, emg, axis=0, zi=zi)
        rectified = np.abs(high)
        zi = sosfilt_zi(lp)[:, :, None] * rectified[0][None, None, :]
        envelope, _ = sosfilt(lp, rectified, axis=0, zi=zi)
    else:
        raise ValueError(cfg.filter_mode)
    return high.astype(np.float32), envelope.astype(np.float32)



def prepare_runs(emg, labels, rep, cfg, augment=None):
    """Augmentation solo su copie di tratti RAW train, condivisa dai due rami.

    Il plugin non vede validation/test. Ordine canali, tempo e labels invariati.
    Le copie si aggiungono ai segnali puliti e non entrano nelle normalizzazioni.
    """
    bounds = run_bounds(rep)
    runs = []
    rng = np.random.default_rng(cfg.seed)
    for run_id, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        split = next(k for k in ('train', 'val', 'test') if rep[a] in getattr(cfg, f'{k}_reps'))
        copies = cfg.augmentation_copies if split == 'train' and augment else 0
        for copy_id in range(copies + 1):
            raw = emg[a:b]
            if copy_id:
                raw = np.asarray(augment(raw.copy(), fs=cfg.fs, rng=rng), dtype=np.float32)
                if raw.shape != emg[a:b].shape or not np.isfinite(raw).all():
                    raise ValueError('Augmentation deve restituire EMG finito con shape e allineamento invariati')
            hp, env = preprocess_emg(raw, cfg)
            # Griglia globale dello starter: fine finestre 39,44,49,... a 200 Hz.
            start = max(a, cfg.window - 1)
            start += (cfg.window - 1 - start) % cfg.hop
            ids = np.arange(start, b, cfg.hop, dtype=np.int64)
            if len(ids) == 0: continue
            # Mask benchmark: ultimi 200 ms tutti della stessa vera classe/run.
            changes = np.r_[0, np.flatnonzero(labels[a + 1:b] != labels[a:b - 1]) + 1]
            local = ids - a
            last = changes[np.searchsorted(changes, local, side='right') - 1]
            pure = (local >= cfg.window - 1) & ((local - last) >= cfg.window - 1)
            runs.append(dict(run_id=run_id, copy_id=copy_id, split=split, a=int(a), b=int(b),
                             hp=hp, env=env, index=ids, y=labels[ids], pure=pure))
    return runs



def fit_signal_scaler(runs):
    train = [r for r in runs if r['split'] == 'train' and r['copy_id'] == 0]
    hp = np.concatenate([r['hp'] for r in train])
    env = np.concatenate([r['env'] for r in train])
    mu, sd = hp.mean(0), hp.std(0) + 1e-6
    # Clamp solo per la trasformazione logaritmica, non dentro la pipeline del compagno.
    log_env = np.log1p(np.maximum(env, 0) / sd)
    return dict(hp_mu=mu, hp_sd=sd, env_mu=log_env.mean(0), env_sd=log_env.std(0) + 1e-6)



def add_features(runs, scaler, cfg, fit=True):
    taper = get_window('hann', cfg.stft_window, fftbins=True).astype(np.float32)
    denominator = cfg.fs * np.sum(taper ** 2)
    for r in runs:
        hp = (r['hp'] - scaler['hp_mu']) / scaler['hp_sd']
        env = np.log1p(np.maximum(r['env'], 0) / scaler['hp_sd'])
        env = (env - scaler['env_mu']) / scaler['env_sd']
        local = r['index'] - r['a']
        padded = np.pad(hp, ((cfg.stft_window - 1, 0), (0, 0)))
        frame = sliding_window_view(padded, cfg.stft_window, axis=0)[local].transpose(0, 2, 1)
        power = np.abs(np.fft.rfft(frame * taper[None, :, None], axis=1)) ** 2 / denominator
        if cfg.stft_window % 2 == 0: power[:, 1:-1] *= 2
        else: power[:, 1:] *= 2
        r['spec'] = np.log10(power + 1e-10).astype(np.float32)
        r['env_frame'] = env[local].astype(np.float32)
        padded_env = np.pad(env, ((cfg.window - 1, 0), (0, 0)))
        r['windows'] = sliding_window_view(padded_env, cfg.window, axis=0)[local].transpose(0, 2, 1).copy()
    if fit:
        train_spec = np.concatenate([r['spec'] for r in runs if r['split'] == 'train' and r['copy_id'] == 0])
        scaler.update(spec_mu=train_spec.mean(0), spec_sd=train_spec.std(0) + 1e-6)
    for r in runs:
        r['spec'] = ((r['spec'] - scaler['spec_mu']) / scaler['spec_sd'])[..., None].astype(np.float32)
        del r['hp'], r['env']
    return runs
