# Free-surface turbulence

Download the MAT files from Zenodo and place them alongside this README before running the example below. You can cite all versions by using the DOI [10.5281/zenodo.25087309](https://doi.org/10.5281/zenodo.25087309).

## Experimental setup

These files contain 2D particle positions and reference trajectories from a free-surface turbulence experiment. Tracer particles float on the surface of a water tank in which a jet array generates turbulence with zero mean flow. Surface convergence concentrates particles into dense clusters, and divergence creates sparsely populated regions.

The camera recorded 16,000 consecutive frames at 1,000 frames per second (fps) with a resolution of 1600 x 1664 pixels. At this rate, particles moved approximately 0.2 pixels between frames, much less than either the particle-image radius (approximately 6 pixels) or the mean interparticle spacing. The reference trajectories were reconstructed by nearest-neighbor linking at the original recording rate. Sampling those trajectories at the same intervals as the particle positions provides ground truth for each sequence.

The apparatus is described in the following papers.

- Y. Li, Y. Wang, Y. Qi, and F. Coletti, *Relative dispersion in free-surface turbulence*, Journal of Fluid Mechanics **993**, R2 (2024). [doi:10.1017/jfm.2024.637](https://doi.org/10.1017/jfm.2024.637)
- Y. Qi, Y. Li, and F. Coletti, *Small-scale dynamics and structure of free-surface turbulence*, Journal of Fluid Mechanics **1007**, A3 (2025). [doi:10.1017/jfm.2025.139](https://doi.org/10.1017/jfm.2025.139)

## Files and downsampling

In `extracted_<skip>.mat`, `<skip>` counts the recorded frames omitted between consecutive output frames. Each file therefore retains every `<skip + 1>`-th frame of the same recording.

| File | Recorded frames per step | Effective fps | Output frames | Global displacement ratio (SI S4.6) |
| --- | ---: | ---: | ---: | ---: |
| `extracted_4.mat` | 5 | 200 | 3,200 | Not reported |
| `extracted_19.mat` | 20 | 50 | 800 | 10.147 |
| `extracted_31.mat` | 32 | 31.25 | 500 | 6.354 |

The SI Appendix reports tracking results for the 800- and 500-frame sequences in Table S20. The 500-frame sequence is the quantitative experimental benchmark in the main text (Figure 5). For this sequence, SI Section S4.6 reports framewise appearance and disappearance fractions of 0.266% and 0.439%, respectively. The corresponding cumulative fractions are 31.6% and 72.1%.

## MAT file format

Each file contains two MATLAB variables.

- `centres` is a `T x 1` cell array, where `T` is the number of output frames. Cell `centres{t}` contains an `N_t x 2` matrix of float64 pixel coordinates `[x, y]`, with one row per particle in frame `t`.
- `tracks` is an `M x 4` float64 reference matrix with columns `[x, y, track_id, frame_id]`. Each row represents one observation. Both IDs are integer-valued and start at 1. Track IDs identify trajectories within the file, and frame IDs index the downsampled sequence. For every frame, its reference rows contain exactly the coordinate pairs in the corresponding cell of `centres`.

The following counts and pixel ranges are measured from the files. The reference track count is the number of distinct `track_id` values.

| File | Min particles/frame | Max particles/frame | Mean particles/frame | Rows in `tracks` | Reference tracks |
| --- | ---: | ---: | ---: | ---: | ---: |
| `extracted_4.mat` | 145 | 648 | 217.8390625 | 697,085 | 954 |
| `extracted_19.mat` | 145 | 648 | 218.02125 | 174,417 | 948 |
| `extracted_31.mat` | 145 | 648 | 218.164 | 109,082 | 947 |

| File | Min x (px) | Max x (px) | Min y (px) | Max y (px) |
| --- | ---: | ---: | ---: | ---: |
| `extracted_4.mat` | 3.5065367397392744 | 1660.4984583897844 | 3.5018969199900036 | 1596.4985618531048 |
| `extracted_19.mat` | 3.5065367397392744 | 1660.4907920273265 | 3.5533275674528886 | 1596.4946470203338 |
| `extracted_31.mat` | 3.5662596227824497 | 1660.4736747792945 | 3.5220058576161453 | 1596.498269677046 |

## Run GOT 2D

From this directory, run the pretrained 2D tracker on the 500-frame sequence. The output MAT file contains the predicted trajectories.

```bash
cd ../GOT_2D
python track.py --input ../freesurface/extracted_31.mat --output /tmp/freesurface_31_pred.mat --device cuda:0
```
