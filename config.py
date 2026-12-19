from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    fs: int = 200
    channels: int = 16
    classes: int = 24
    train_reps: tuple = (1, 3, 5, 6)
    val_reps: tuple = (2,)
    test_reps: tuple = (4,)
    window: int = 40                 # 200 ms: stesso benchmark del corso
    hop: int = 5                     # 25 ms, stessa griglia per tutte le reti
    stft_window: int = 64            # 320 ms: riferimento sequenziale verificato
    filter_mode: str = 'causal'       # offline_zero_phase e' una ablation distinta
    adaptation_ms: float = 300.0
    block_frames: int = 128
    context_frames: int = 64
    lstm_units: int = 64
    dropout: float = .2
    epochs: int = 60
    batch_sequence: int = 8
    batch_cnn: int = 256
    lr: float = .001
    patience: int = 12
    seed: int = 0
    augmentation_copies: int = 1
