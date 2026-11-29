# ESPCN

Code for the ESPCN part of our image super-resolution project, focused on 4× upscaling.

## Files

- `espcn.py` - RGB ESPCN model with pixel shuffle.
- `train_espcn.py` - trains the model and saves best/latest checkpoints, loss history, and curves.
- `benchmark_espcn.py` - measures PSNR, SSIM, latency, parameter count, and estimated convolution MACs.
- `visualize_espcn.py` - creates LR, ESPCN, and HR comparison images.
- `pairs.py` - loads prepared pairs and creates a reproducible split.
- `ESPCN_DESIGN_AND_RESULTS.md` - design decisions, T4 results, and limitations.

## Dataset and split

Run commands from the repository root. `--pairs Data` reads `Data/ESPCN/hr` and `Data/ESPCN/lr/x4`. If `Data/SRCNN` is available, its sorted eligible 800×1200 JPEG filenames define the pool, provided matching ESPCN pairs exist. Otherwise, recovered ESPCN filenames define the pool. Seed 42 creates an 80/20 train/test split, then 10% of the remaining training pool is used for validation. Exact held-out membership has not been verified against Rafael's saved filename list. The best checkpoint is selected by validation MSE. Prepared RGB NPZ files are also supported.

## Run

```bash
python ESPCN/train_espcn.py --pairs Data --scale 4 --epochs 1 --max-pairs 2 --batch-size 1 --output runs/espcn_smoke
python ESPCN/train_espcn.py --pairs Data --scale 4 --epochs 20 --batch-size 4 --output runs/espcn_4x
python ESPCN/benchmark_espcn.py --pairs Data --checkpoint runs/espcn_4x/best.pt --output runs/espcn_4x/benchmark.csv
python ESPCN/visualize_espcn.py --pairs Data --checkpoint runs/espcn_4x/best.pt --output runs/espcn_4x/comparisons.png
```

The benchmark CSV records each held-out filename. With SRCNN folders, PSNR uses luminance and an 8-pixel edge crop. With recovered ESPCN-only folders or NPZ data, PSNR uses RGB over the full image; RGB SSIM is reported separately. The recovered-data run is ESPCN-only, so it is not a head-to-head result. For fair quality comparison, score both models on the same held-out filenames and metric protocol. For latency, use the same device, precision, warmup count, and timing procedure.
