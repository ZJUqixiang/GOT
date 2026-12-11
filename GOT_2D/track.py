"""Track particles in a dual-frame or multi-frame MATLAB file."""

import argparse
from pathlib import Path

from got import load_tracking_model, track_sequence
from got.io import load_frame_mat, save_prediction_mat
from got.model import DEFAULT_CHECKPOINT, DEFAULT_MULTI_SCALE_K, DEFAULT_NB_ITER, DEFAULT_NUM_CANDIDATES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input .mat file containing particle centres")
    parser.add_argument("--output", type=Path, required=True, help="Output .mat file")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--multi-scale-k", type=int, nargs="+", default=DEFAULT_MULTI_SCALE_K)
    parser.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--nb-iter", type=int, default=DEFAULT_NB_ITER)
    parser.add_argument("--device", help="PyTorch device, such as cuda:0 or cpu")
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.error("Input MAT and output MAT paths must be distinct")

    frames, _ = load_frame_mat(args.input)
    model, _ = load_tracking_model(
        args.checkpoint, args.device, multi_scale_k=args.multi_scale_k,
        num_candidates=args.num_candidates, nb_iter=args.nb_iter,
    )
    result = track_sequence(model, frames)
    save_prediction_mat(args.output, frames, result.tracks)
    print(f"Saved {len(result.tracks)} rows from {len(frames)} frames to {args.output}")
    print(f"Matched links: {sum(result.matched_per_pair)}")


if __name__ == "__main__":
    main()
