# Lagrangian tracking via learned assignment from neighborhood geometry

Official code and pretrained model weights for **Geometric-based Optimal Transportation (GOT)**, a deep-learning framework for two- and three-dimensional Lagrangian particle tracking.

GOT learns multiscale neighborhood descriptors from relative particle positions and uses dustbin-augmented optimal transport to score candidate correspondences between frames. A dustbin row and column represent particle appearance and disappearance. The tracker selects links using dustbin scores, mutual nearest neighbors, and candidate membership.

## Repository Structure

```text
GOT/
├── README.md
├── environment.yml
├── freesurface/
│   └── README.md                           # Experimental data guide
├── GOT_2D/
│   ├── README.md
│   ├── train.py
│   ├── track.py
│   ├── got/
│   ├── checkpoints/
│   │   └── best_checkpoint.params          # Full pretrained 2D model weights
│   ├── data/
│   │   └── PTVflow2D_Dataset_index/        # 10 train + 10 validation NPZ samples
│   └── experiments/                        # Training output checkpoints
└── GOT_3D/
    ├── README.md
    ├── train.py
    ├── track.py
    ├── got/
    ├── checkpoints/
    │   └── best_checkpoint.params          # Full pretrained 3D model weights
    ├── data/
    │   └── FluidFlow3D_norm_idx/           # 10 train + 10 validation NPZ samples
    └── experiments/                        # Training output checkpoints
```

## Free-surface turbulence dataset

Download the experimental MAT files from Zenodo and place them in the repository’s `freesurface/` directory. For the 500-frame tracking example below, only `extracted_31.mat` is required. See the [dataset guide](freesurface/README.md) for the other sequences, sampling rates, and MAT file format.

You can cite all versions by using the DOI [10.5281/zenodo.25087309](https://doi.org/10.5281/zenodo.25087309).

## Pretrained Weights

The full pretrained weights used for inference are located at:

- **2D**: `GOT_2D/checkpoints/best_checkpoint.params`
- **3D**: `GOT_3D/checkpoints/best_checkpoint.params`

`track.py` loads these files by default. Checkpoints under `experiments/` are example outputs from short sample-subset training runs rather than the full pretrained models.

## Environment Setup

From the repository root, create the shared Conda environment for 2D and 3D tracking.

```bash
conda env create -f environment.yml
conda activate got
```

The environment pins Python 3.8, PyTorch 1.10.1, and CUDA toolkit 11.3. The optional `knn_cuda` extension accelerates neighbor search on CUDA tensors.

## Inference

Starting from the repository root, run the example for your data. Each tracker loads `checkpoints/best_checkpoint.params` from its own model directory by default.

### GOT 2D

```bash
cd GOT_2D
python track.py --input /path/to/input_2d.mat --output /path/to/output_2d.mat --device cuda:0
```

After downloading `extracted_31.mat` to `freesurface/`, track the 500-frame experimental sequence from `GOT_2D`.

```bash
python track.py --input ../freesurface/extracted_31.mat --output /tmp/freesurface_31_pred.mat --device cuda:0
```

### GOT 3D

```bash
cd GOT_3D
python track.py --input /path/to/input_3d.mat --output /path/to/output_3d.mat --device cuda:0
```

Use `--device cpu` to run on CPU, or `--checkpoint /path/to/model.params` to specify another checkpoint.

## Training

Each model directory includes 10 training and 10 validation `NPZ` samples under `data/` for quick verification (use `--batch-size 2 --test-batch-size 2` on the 10-sample subset, or point `--dataset-dir` to the full dataset):

### GOT 2D

```bash
cd GOT_2D
python train.py --dataset-dir data/PTVflow2D_Dataset_index --output-dir experiments/train --batch-size 2 --test-batch-size 2 --device cuda:0
```

### GOT 3D

```bash
cd GOT_3D
python train.py --dataset-dir data/FluidFlow3D_norm_idx --output-dir experiments/train --batch-size 2 --test-batch-size 2 --device cuda:0
```

Both trainers use AdamW with a learning rate of 0.01, weight decay of 0.0001, and a random seed of 42. Each epoch writes a numbered checkpoint and `last_checkpoint.params`. Validation match accuracy determines which model is saved as `best_checkpoint.params`. See `GOT_2D/README.md` and `GOT_3D/README.md` for input formats, or run either command with `--help` for its full option list.
