import unittest
import numpy as np
from config import Config
from augmentation import augment_emg
from preprocessing import prepare_runs, fit_signal_scaler, add_features
from windows import make_data, validate_course_grid


class PipelineTest(unittest.TestCase):
    def test_split_and_alignment(self):
        cfg = Config()
        rep = np.repeat(np.arange(1, 7), 1200)
        labels = np.tile(np.repeat(np.arange(24), 50), 6)
        signal = np.random.default_rng(42).normal(size=(len(rep), 16)).astype('float32')
        runs = prepare_runs(signal, labels, rep, cfg, augment_emg)
        self.assertEqual([r['split'] for r in runs if r['copy_id']], ['train'] * 4)
        validate_course_grid(runs, labels, rep, cfg)
        runs = add_features(runs, fit_signal_scaler(runs), cfg)
        for split in ('val', 'test'):
            indices = []
            for model in ('fusion', 'cnn_envelope', 'spectral'):
                data = make_data(runs, split, model, cfg)
                indices.append(data['index'][data['mask'].astype(bool)])
                self.assertTrue(all(np.isfinite(v).all() for v in data['inputs'].values()))
            for ids in indices[1:]:
                np.testing.assert_array_equal(ids, indices[0])
