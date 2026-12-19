from __future__ import annotations

from pathlib import Path
from scipy.io import loadmat
import hashlib
import io
import json
import numpy as np
import pandas as pd
import re
import zipfile


def write_json(path, value):
    def clean(x):
        if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)): return [clean(v) for v in x]
        if isinstance(x, np.ndarray): return clean(x.tolist())
        if isinstance(x, np.generic): return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x): return None
        return x
    Path(path).write_text(json.dumps(clean(value), indent=2, ensure_ascii=False), encoding='utf-8')



def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()



def discover_data(source, cache):
    """Legge directory, Data.zip o Group Project.zip, senza estrarre codice esterno."""
    source, cache = Path(source), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(r'S(\d+)_E3_.*\.mat$', re.I)
    found = {}

    def register(p):
        m = pattern.fullmatch(p.name)
        if not m: return
        subject = int(m.group(1))
        if subject in found and sha256(p) != sha256(found[subject]):
            raise ValueError(f'Due file diversi per S{subject}: {p} e {found[subject]}')
        found[subject] = p

    def read_zip(z, depth=0):
        if depth > 2: return
        for info in z.infolist():
            name = Path(info.filename).name
            if '__MACOSX' in info.filename: continue
            if pattern.fullmatch(name):
                payload = z.read(info)
                target = cache / name
                if target.exists() and hashlib.sha256(payload).hexdigest() != sha256(target):
                    raise ValueError(f'File dati duplicato non identico: {name}')
                if not target.exists(): target.write_bytes(payload)
                register(target)
        if not found:
            for info in z.infolist():
                if Path(info.filename).name.lower() == 'data.zip':
                    with zipfile.ZipFile(io.BytesIO(z.read(info))) as inner:
                        read_zip(inner, depth + 1)

    if source.is_dir():
        for p in sorted(source.rglob('*.mat')): register(p)
        if not found:
            for p in sorted(source.rglob('Data.zip')):
                with zipfile.ZipFile(p) as z: read_zip(z)
    elif source.is_file() and source.suffix.lower() == '.zip':
        with zipfile.ZipFile(source) as z: read_zip(z)
    elif source.is_file(): register(source)
    if not found: raise FileNotFoundError(f'Nessun file S*_E3_*.mat trovato in {source}')
    return found



def load_subject(path, cfg):
    mat = {k.lower(): v for k, v in loadmat(path).items()}
    emg = np.asarray(mat['emg'], dtype=np.float32)
    label = np.asarray(mat['restimulus']).ravel().astype(np.int32)
    raw_rep = np.asarray(mat['rerepetition']).ravel().astype(np.int32)
    if emg.shape != (len(label), cfg.channels) or len(raw_rep) != len(label):
        raise ValueError('Shape EMG/etichette/ripetizioni non coerenti')
    if not np.isfinite(emg).all(): raise ValueError('EMG con NaN/Inf: correggere i dati prima del training')
    if not np.array_equal(np.unique(label), np.arange(cfg.classes)):
        raise ValueError('Attese le 24 classi originali 0..23; non rimappare silenziosamente')
    # Criterio del corso: riposo alla ripetizione precedente, iniziale alla successiva.
    rep = pd.Series(np.where(label == 0, np.nan, raw_rep)).ffill().bfill().to_numpy(dtype=np.int32)
    if not np.isin(rep, range(1, 7)).all(): raise ValueError('Ripetizioni attese: 1..6')
    return emg, label, rep
