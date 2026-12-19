from __future__ import annotations

import numpy as np


AUG = dict(scale_min=0.90, scale_max=1.10, scale_probability=0.5,
           noise_fraction=0.02, noise_probability=0.5)


def augment_emg(emg, *, fs, rng):
    """Scaling e jitter del gruppo in unità EMG grezze, su un tratto di training."""
    raw = np.asarray(emg, dtype=np.float32)
    use_scale = rng.random() < AUG['scale_probability']
    use_noise = rng.random() < AUG['noise_probability']
    if not (use_scale or use_noise):
        return raw

    altered = raw.copy()
    if use_scale:
        altered *= np.float32(rng.uniform(AUG['scale_min'], AUG['scale_max']))
    if use_noise:
        sigma = AUG['noise_fraction'] * raw.std(axis=0, keepdims=True)
        altered += rng.standard_normal(raw.shape, dtype=np.float32) * sigma
    return np.clip(altered, -128.0, 127.0)
