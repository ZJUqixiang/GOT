# GOT 2D

GOT_2D tracks particles in two-dimensional particle tracking velocimetry (PTV)
data. GeoDGCNN extracts point descriptors using three neighborhood scales
(3, 9, and 18). GOTMatcher computes dustbin-augmented optimal transport in log
space and links particles using dustbin masking, mutual nearest neighbors, and
candidate membership.

## Environment

From `GOT_2D`, create and activate the shared Conda environment.

```bash
conda env create -f ../environment.yml
conda activate got
```

The optional `knn_cuda` extension accelerates candidate search on CUDA when
available; otherwise candidate search falls back to `torch.cdist` and `topk`.
The two KNN backends can select different candidates when distances are tied.

## Track a sequence

```bash
python track.py --input input.mat --output output.mat
```

The same command accepts two or more frames. The input MAT file contains a cell
array of point coordinates under `centres`, `centre`, `centers`, or `center`.
Each frame supplies its first two columns as `x` and `y`. Rows with nonfinite
coordinates are excluded. MATLAB v7.3/HDF5 files can be re-saved as v7 files
before use.

The MAT output contains a `1 x T` cell array `centres` of float64 arrays and a
float64 matrix `tracks` with columns `[x, y, track_id, frame_id]` sorted by
track ID and frame ID. IDs and frame numbers start at 1. A point without an
incoming link starts a new track, which can continue in later frames.

The default checkpoint is `checkpoints/best_checkpoint.params`. Use `--device cpu`
to track on CPU or `--device cuda:0` to select a GPU. Custom models can be
supplied with `--checkpoint` and their corresponding `--multi-scale-k`,
`--num-candidates`, and `--nb-iter`.

## Train

Train on the bundled subset of 10 training and 10 validation samples with a batch
size of 2. For the full dataset, point `--dataset-dir` to its directory and omit
both batch-size options to use the default of 16 for training and validation.

```bash
python train.py --dataset-dir data/PTVflow2D_Dataset_index --output-dir experiments/train --batch-size 2 --test-batch-size 2
```

The dataset reads `TRAIN*.npz` for training and `TEST*.npz` for validation and
final evaluation. Each file provides `pos1`, `pos2`, `flow`, and zero-based
ground-truth `index`. Each batch shares a birth/death rate sampled uniformly
from the configured interval. Both training and tracking derive the
normalization neighborhood size from the largest graph scale. TF32 is disabled
for both commands.

| Setting | Value |
| --- | --- |
| Points per frame | 512 |
| Training and validation batch size | 16 |
| Epochs | 30 |
| AdamW learning rate | 0.01, fixed |
| Weight decay | 0.0001, fixed |
| Seed | 42, fixed |
| Numbered checkpoints | Every epoch, fixed |
| Birth/death rate | 0.00 to 0.15 |
| Neighborhood sizes | 3, 9, 18 |
| KNN candidates | 36 |
| Sinkhorn iterations | 8 |

Checkpoints and TensorBoard logs are written under the selected output
directory. Every epoch, training updates `last_checkpoint.params` and writes a
numbered `{epoch:03d}.params` file. Validation match accuracy determines which
model is saved as `best_checkpoint.params`. Resuming starts at the epoch after
the one saved and restores AdamW state when present, applying the fixed
learning rate and weight decay. Set `--num-epochs` to a final epoch greater
than the saved epoch. For example, continue a 30-epoch run through epoch 35.

```bash
python train.py --dataset-dir data/PTVflow2D_Dataset_index --output-dir experiments/train \
  --batch-size 2 --test-batch-size 2 \
  --resume experiments/train/checkpoints/last_checkpoint.params --num-epochs 35
```
