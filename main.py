from __future__ import annotations

from augmentation import augment_emg
from config import Config
from experiment import run_experiment
import argparse


def main():
    parser = argparse.ArgumentParser(description="Within-subject NinaPro DB5 E3 decoding")
    parser.add_argument("--data", required=True, help="Directory of MAT files or ZIP archive")
    parser.add_argument("--subjects", default="all", help="Comma-separated subject numbers or all")
    parser.add_argument("--output", default="results")
    parser.add_argument("--stage", choices=["all", "train", "evaluate"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--spectral-ablation", action="store_true")
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    args = parser.parse_args()
    cfg = Config(augmentation_copies=int(not args.no_augmentation))
    run_experiment(args, cfg, augment=None if args.no_augmentation else augment_emg)


if __name__ == "__main__":
    main()
