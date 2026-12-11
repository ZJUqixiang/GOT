"""Track particles in a dual-frame or multi-frame MATLAB file."""

import argparse
from pathlib import Path

import numpy as np

from got import load_tracking_model, track_sequence
from got.io import load_frame_mat, save_prediction_mat
from got.model import DEFAULT_CHECKPOINT, DEFAULT_MULTI_SCALE_K, DEFAULT_NB_ITER, DEFAULT_NUM_CANDIDATES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="MATLAB file containing a centres cell array")
    parser.add_argument("--output", type=Path, required=True, help="Output MATLAB file with centres and tracks")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", help="PyTorch device, such as cuda:0 or cpu")
    parser.add_argument("--multi-scale-k", type=int, nargs="+", default=DEFAULT_MULTI_SCALE_K)
    parser.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--nb-iter", type=int, default=DEFAULT_NB_ITER)
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.error("Input MAT and output MAT paths must be distinct")

    frames, _ = load_frame_mat(args.input)
    model, checkpoint = load_tracking_model(
        args.checkpoint, args.device, multi_scale_k=args.multi_scale_k,
        num_candidates=args.num_candidates, nb_iter=args.nb_iter,
    )
    result = track_sequence(model, frames)
    save_prediction_mat(args.output, frames, result.tracks)
    _, track_lengths = np.unique(result.tracks[:, 3], return_counts=True)
    print(
        f"{len(frames)} frames, {len(result.tracks)} points, {len(track_lengths)} tracks "
        f"({int((track_lengths >= 2).sum())} linked), checkpoint epoch {checkpoint.get('epoch', 'unknown')}"
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
