"""Recompute the reported metrics from local predictions, without retraining."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config
from dataset import discover_data, load_subject, sha256
from evaluation import evaluate_arrays


def verify(folder, source=None):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    cfg = Config()
    if manifest["smoke_only"] or manifest["config"] != json.loads(json.dumps(asdict(cfg))):
        raise ValueError("Expected the full augmented experiment with default parameters")
    data = discover_data(source or folder / "_data", folder / "_data")
    expected = pd.read_csv(folder / "metrics.csv").set_index(["subject", "variant", "protocol"])
    subjects = manifest["subjects"]
    variants = manifest["variants"]
    if not expected.index.is_unique or len(expected) != 4 * len(subjects) * len(variants):
        raise ValueError("Incomplete or duplicated result rows")
    records, scores = [], {}
    for subject in subjects:
        if sha256(data[subject]) != manifest["input_sha256"][str(subject)]:
            raise ValueError(f"Input mismatch for S{subject}")
        _, labels, reps = load_subject(data[subject], cfg)
        reference = {}
        for variant in variants:
            path = folder / f"S{subject}" / variant
            for split, allowed in [("validation", cfg.val_reps), ("test", cfg.test_reps)]:
                with np.load(path / f"{split}_predictions.npz", allow_pickle=False) as archive:
                    arrays = dict(archive)
                idx = arrays["index"]
                if not np.all(np.diff(idx) > 0) or not np.isin(reps[idx], allowed).all():
                    raise ValueError(f"Bad {split} targets in {path}")
                pure = arrays["pure_window_mask"]
                starts = idx - cfg.window + 1
                if np.any(starts < 0):
                    raise ValueError("Incomplete target windows")
                y = np.lib.stride_tricks.sliding_window_view(labels, cfg.window)[starts]
                rep = np.lib.stride_tricks.sliding_window_view(reps, cfg.window)[starts]
                np.testing.assert_array_equal(pure, (y == labels[idx, None]).all(1) &
                                              (rep == reps[idx, None]).all(1))
                np.testing.assert_array_equal(idx, reference.setdefault(split, idx))
                for row in evaluate_arrays(arrays, labels, cfg):
                    protocol = row["protocol"]
                    if split == "validation":
                        if protocol == "course_pure":
                            scores.setdefault(variant, []).append(row["balanced_accuracy"])
                        continue
                    saved = expected.loc[(subject, variant, protocol)]
                    for key in ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa",
                                "movement_accuracy", "targets", "class_count", "coverage"):
                        np.testing.assert_allclose(row[key], saved[key], rtol=0, atol=1e-10)
                    records.append(dict(subject=subject, variant=variant, **row))
    selected = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    eligible = {v: np.mean(scores[v]) for v in ("fusion", "cnn_envelope")}
    if eligible[selected["selected_variant"]] < max(eligible.values()):
        raise ValueError("Selection disagrees with validation scores")
    print("Mean validation balanced accuracy", eligible)
    return pd.DataFrame(records).groupby(["variant", "protocol"])[
        ["accuracy", "balanced_accuracy", "macro_f1", "coverage"]
    ].agg(["mean", "std"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Full run including _data and saved predictions")
    parser.add_argument("--data", type=Path, help="Original input if the run used a directory")
    args = parser.parse_args()
    print(verify(args.folder, args.data).to_string())
