"""Train a graph optimal transport model on the PTVflow2D NPZ splits."""

import argparse
from pathlib import Path

import torch

from got.model import DEFAULT_MULTI_SCALE_K, DEFAULT_NB_ITER, DEFAULT_NUM_CANDIDATES
from got.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/PTVflow2D_Dataset_index"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/train"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--test-batch-size", type=int, default=16)
    parser.add_argument("--num-epochs", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--birth-death-min", type=float, default=0.0)
    parser.add_argument("--birth-death-max", type=float, default=0.15)
    parser.add_argument("--multi-scale-k", type=int, nargs="+", default=DEFAULT_MULTI_SCALE_K)
    parser.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--nb-iter", type=int, default=DEFAULT_NB_ITER)
    args = parser.parse_args()
    if min(args.num_epochs, args.batch_size, args.test_batch_size) < 1:
        parser.error("Epoch count and batch sizes must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")

    Trainer(args).fit()


if __name__ == "__main__":
    main()
