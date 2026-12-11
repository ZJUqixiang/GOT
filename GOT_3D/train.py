"""Train a graph optimal transport model on the FluidFlow3D NPZ splits."""

import argparse
from pathlib import Path

from got.model import DEFAULT_MULTI_SCALE_K, DEFAULT_NB_ITER, DEFAULT_NUM_CANDIDATES
from got.trainer import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/FluidFlow3D_norm_idx"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/train"))
    parser.add_argument("--resume", type=Path, help="Resume from a .params checkpoint")
    parser.add_argument("--device", help="PyTorch device, such as cuda:0 or cpu")
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--test-batch-size", type=int, default=16)
    parser.add_argument("--num-epochs", type=int, default=30, help="Final epoch number")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--birth-death-min", type=float, default=0.0)
    parser.add_argument("--birth-death-max", type=float, default=0.15)
    parser.add_argument("--multi-scale-k", type=int, nargs="+", default=DEFAULT_MULTI_SCALE_K)
    parser.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--nb-iter", type=int, default=DEFAULT_NB_ITER)
    args = parser.parse_args()
    if min(args.batch_size, args.test_batch_size, args.num_epochs) < 1:
        parser.error("batch sizes and num-epochs must be positive")
    if args.num_points < 2 or args.num_workers < 0:
        parser.error("num-points must be at least 2 and num-workers must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
