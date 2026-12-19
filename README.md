# Hand gesture decoding from surface EMG

Can a model combining muscle activation and frequency content distinguish 23 hand movements and rest? This project compares two within-subject classifiers on NinaPro DB5, exercise 3 (16 channels at 200 Hz). Each subject has a separate model.

## Results on held-out repetition 4

The fusion model reached **78.05% balanced accuracy** on single-label windows, a gain of 5.00 percentage points over the envelope CNN. Including transitions reduced its balanced accuracy to 74.62%. Values below are means across ten subjects. The uncertainty shown is the sample standard deviation across subjects.

| Evaluation | Model | Accuracy | Balanced accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| Single-label windows | Envelope CNN | 86.61% | 73.06% ± 6.22 | 0.712 |
| Single-label windows | Fusion | 88.52% | 78.05% ± 7.11 | 0.746 |
| Continuous | Envelope CNN | 83.69% | 69.78% ± 5.89 | 0.675 |
| Continuous | Fusion | 85.47% | 74.62% ± 6.82 | 0.702 |

The single-label mask retained 96.06% of evaluation targets on average. The continuous protocol keeps all targets. Results come from the original augmented notebook run, recomputed from saved probabilities and source labels with [verify_results.py](verify_results.py). This measures generalization to another repetition of a known subject. A new subject would need separate evaluation.

## Models and selection

- **Envelope CNN** processes 200 ms windows using three convolution blocks and global average pooling (149,208 parameters).
- **Fusion** combines a 2D CNN on 320 ms STFT frames with causal 1D convolutions over the envelope. A 64-unit LSTM integrates the embeddings across time (92,280 parameters).
- **Spectral** is an optional ablation without the envelope branch. The two main models differ in temporal context and architecture, so the comparison alone cannot isolate the contribution of the STFT.

Repetitions 1, 3, 5 and 6 train both models. Repetition 2 selects each checkpoint and ranks the two architectures before testing. Mean validation balanced accuracy was 81.33% for fusion and 73.64% for the CNN. The test repetition is excluded from selection.

## Run locally

Use a virtual environment with Python 3.12 and TensorFlow 2.21. Supply an authorized archive or directory of `S*_E3_*.mat` files with `emg`, `restimulus` and `rerepetition`. Labels must span 0–23. No dataset is downloaded.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python main.py --data Data.zip --subjects 1 --smoke --output results-smoke
python main.py --data Data.zip --output results
python verify_results.py results
```

The smoke run checks training, checkpoint loading and evaluation with a reduced training budget. Its scores are unsuitable for reporting. For a directory input, pass the same `--data` directory to the verifier. It checks input hashes, held-out repetitions, temporal alignment, masks, probability normalization, validation selection and all four test protocols. Keep the local input and prediction files available.

Use `--resume` with an unchanged run manifest. Start a new output directory after editing the experiment code or switching options. Use `--spectral-ablation` for the extra model or `--no-augmentation` for a control.

## Code map

1. [main.py](main.py) passes CLI settings and [config.py](config.py) defaults to [experiment.py](experiment.py).
2. [dataset.py](dataset.py) assigns rest to the preceding repetition and backfills initial rest. [augmentation.py](augmentation.py) adds training copies with random scaling and noise.
3. [preprocessing.py](preprocessing.py) filters each contiguous run separately. [windows.py](windows.py) aligns targets every 25 ms and checks the 200 ms benchmark grid.
4. [models.py](models.py) defines the networks. [training.py](training.py) selects checkpoints on validation data.
5. [evaluation.py](evaluation.py) computes metrics. [plots.py](plots.py) renders comparisons and confusion matrices. [test_pipeline.py](test_pipeline.py) checks alignment on synthetic signals.
