# GOT 3D

GOT_3D tracks particles in 3D point-cloud sequences. GeoDGCNN extracts descriptors
on 4-, 16-, and 32-neighbor graphs. An eight-iteration dustbin Sinkhorn solver
scores up to 64 spatial candidates per particle. Dustbin gating, mutual
nearest-neighbor matching, and candidate verification determine each frame link.

## Environment

From `GOT_3D`, create and activate the shared Conda environment.

```bash
conda env create -f ../environment.yml
conda activate got
```

GOT imports the optional `knn_cuda` extension only when PyTorch detects a GPU.
CUDA tensors use the extension when available. CPU tensors and installations
without the extension use `torch.cdist` and `topk`. Distance ties can produce
different candidates across backends.

The pretrained checkpoint is `checkpoints/best_checkpoint.params`.

## Track a sequence

```bash
python track.py --input input.mat --output output.mat --device cuda:0
```

Supply a MATLAB file with a cell array of two or more frames under one of
`centres`, `centre`, `center`, or `centers`. Each cell contains an `N x 3`
array of particle coordinates. The CLI handles all consecutive pairs,
including dual-frame input. Pairs with fewer than two points in either
frame produce no links.

For each consecutive pair, tracking centers both frames on the source frame.
It scales them by the source frame's median KNN radius, using up to 32
neighbors by default. Output coordinates retain their original scale and use
float64. The `tracks` array has columns `x, y, z, track_id, frame_id`,
ordered by track ID and frame ID. Track and frame IDs start at one. Unlinked
particles receive their own track ID. The output `centres` is a
`1 x T` cell array of float64 coordinates.

Use `--checkpoint` to select another checkpoint. The CUDA device is selected
automatically when available. Run `python track.py --help` for all options.

## Train

Train on the bundled subset of 10 training and 10 validation samples with a batch
size of 2. For the full dataset, point `--dataset-dir` to its directory and omit
both batch-size options to use the default of 16 for training and validation.

```bash
python train.py --dataset-dir data/FluidFlow3D_norm_idx --output-dir experiments/train --batch-size 2 --test-batch-size 2
```

The dataset directory must contain at least one full training batch of
`TRAIN*.npz` samples and at least one `TEST*.npz` sample. Each sample contains
`pos1`, `pos2`, `flow`, and a zero-based `index` mapping particles from
`pos1` into `pos2` (`-1` denotes no match). Each sample must contain at least as
many valid pairs as the requested point count.

Defaults are 2,048 sampled points, batch size 16, 30 epochs, and a batch-shared
birth/death rate uniformly sampled from 0 to 0.15. Training uses a fixed random
seed of 42, and AdamW uses a fixed learning rate of 0.01 and a fixed weight
decay of 0.0001. Training uses SciPy KNN-radius normalization and a dustbin
negative log-likelihood loss.

Checkpoints are saved in the output directory's `checkpoints` subdirectory:
`last_checkpoint.params` holds the latest epoch, `best_checkpoint.params` holds
the best validation match accuracy, and every epoch also saves a numbered
checkpoint (`001.params`, `002.params`, ...). To resume from the latest
checkpoint:

```bash
python train.py --dataset-dir data/FluidFlow3D_norm_idx --output-dir experiments/train \
  --batch-size 2 --test-batch-size 2 \
  --resume experiments/train/checkpoints/last_checkpoint.params --num-epochs 35
```

Resume starts at the saved epoch plus one and restores optimizer state when
present, applying the fixed learning rate and weight decay. To run additional
epochs, set `--num-epochs` to a final epoch greater than the saved epoch.
The example continues a 30-epoch run through epoch 35.
