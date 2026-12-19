# Hand gesture decoding from surface EMG

How much does a frequency-domain branch add to an envelope CNN? This within-subject experiment compares two classifiers on NinaPro DB5 exercise 3 (16 channels at 200 Hz, 23 movements plus rest).

| Variant | Input and network |
| --- | --- |
| cnn_envelope | 200 ms envelope windows, 1D convolutions |
| fusion | Frame-wise STFT CNN and causal envelope convolutions followed by an LSTM |
| spectral | Optional ablation with the envelope branch removed |

## Run

Use Python 3.11 in a virtual environment. Supply your own authorized directory of S1_E3_*.mat files (or ZIP) with emg, restimulus and rerepetition. Labels must span 0–23. No download is triggered.

```bash
python -m pip install -r requirements.txt
python -m unittest
python main.py --data data --subjects 1 --smoke --output results-smoke
python main.py --data data --output results --spectral-ablation
```

The smoke run uses reduced training and is unsuitable for reporting. Use --resume with identical settings to reuse completed training runs. Use --no-augmentation with a separate output directory for a control. Inspect manifest.json, validation_selection.csv, selection.json and metrics.csv inside the output directory.

## Protocol and code map

1. main.py passes CLI settings and config.py defaults to experiment.py. dataset.py assigns rest to the preceding repetition, backfilling initial rest.
2. Repetitions 1, 3, 5 and 6 train each subject's models. Repetition 2 selects checkpoints and repetition 4 tests them. augmentation.py modifies training copies only.
3. preprocessing.py filters each run separately and builds envelope and spectral features. windows.py aligns targets every 25 ms and checks the 200 ms single-label benchmark against the original sample grid.
4. models.py defines the networks. training.py scores checkpoints on validation data. The main comparison selects by mean validation balanced accuracy across subjects.
5. evaluation.py computes metrics and plots.py renders comparisons and confusion matrices. Report the evaluation mask alongside each score. Single-label windows exclude transitions and do not estimate continuous online performance.

The synthetic test checks split handling, feature finiteness and target alignment. It does not measure gesture accuracy or generalization to unseen subjects.
