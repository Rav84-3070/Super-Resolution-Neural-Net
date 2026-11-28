# ESPCN

Code for the ESPCN part of our image super-resolution project. The initial focus is 4x upscaling.

## Files

- `espcn.py` - CNN model with pixel shuffle at the end.
- `train_espcn.py` - trains the model, keeps the best checkpoint, and plots training/validation loss.
- `benchmark_espcn.py` - measures PSNR, SSIM, and inference time; also reports parameter count and estimated convolution MACs.
- `visualize_espcn.py` - makes side-by-side images for the report.
- `pairs.py` - loads the prepared LR/HR arrays. This does not generate the dataset.

## Shared 4× dataset

Run from the repository root. Pass the shared `Data` folder as `--pairs` to
read `Data/ESPCN/hr` and `Data/ESPCN/lr/x4` directly. File names must match
those under `Data/SRCNN`. The loader recreates SRCNN's sorted 800×1200 JPEG
filter and scikit-learn 80/20 split with seed 42. ESPCN uses the first 10%
of the shuffled SRCNN training pool for validation and selects its best
checkpoint by validation MSE. Prepared RGB NPZ files are still supported.

```bash
python ESPCN/train_espcn.py --pairs Data --scale 4 --epochs 1 --max-pairs 2 --batch-size 1 --output runs/espcn_smoke
python ESPCN/train_espcn.py --pairs Data --scale 4 --epochs 20 --batch-size 4 --output runs/espcn_4x
python ESPCN/benchmark_espcn.py --pairs Data --checkpoint runs/espcn_4x/best.pt --output runs/espcn_4x/benchmark.csv
python ESPCN/visualize_espcn.py --pairs Data --checkpoint runs/espcn_4x/best.pt --output runs/espcn_4x/comparisons.png
```

The benchmark CSV identifies each held-out image by filename. PSNR uses
luminance and excludes eight pixels on each side, matching the SRCNN
evaluation. RGB SSIM is reported separately because the SRCNN script
does not report SSIM. Benchmark both checkpoints under the same device,
precision, warmup and timing procedure before comparing latency.
