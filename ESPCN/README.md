# ESPCN

Code for the ESPCN part of our image super-resolution project. The initial focus is 4× upscaling.

## Files

- `espcn.py` - RGB ESPCN model with pixel shuffle.
- `train_espcn.py` - trains the model, saves the best checkpoint, and plots training and validation loss.
- `benchmark_espcn.py` - measures PSNR, SSIM, and inference time; reports parameter count and estimated convolution MACs.
- `visualize_espcn.py` - creates side-by-side LR, ESPCN, and HR images.
- `pairs.py` - loads prepared LR/HR arrays or matched image folders. It does not generate the dataset.
- `ESPCN_DESIGN_AND_RESULTS.md` - explains the design choices, completed T4 run, results, and limitations.

## Dataset and split

Run commands from the repository root and pass the shared `Data` folder as `--pairs` to read `Data/ESPCN/hr` and `Data/ESPCN/lr/x4` directly. If `Data/SRCNN` is available, its sorted, eligible 800×1200 JPEG filenames define the split pool; each selected filename must have a matching ESPCN pair. If only recovered ESPCN data is available, the ESPCN filenames define the pool. The loader applies a seeded 80/20 split (seed 42), then reserves 10% of the remaining pool for validation. The exact held-out membership still needs to be checked against Rafael's saved filename list. The best checkpoint is selected by validation MSE. Prepared RGB NPZ files are also supported.

## Run

```bash
python ESPCN/train_espcn.py --pairs Data --scale 4 --epochs 1 --max-pairs 2 --batch-size 1 --output runs/espcn_smoke
python ESPCN/train_espcn.py --pairs Data --scale 4 --epochs 20 --batch-size 4 --output runs/espcn_4x
python ESPCN/benchmark_espcn.py --pairs Data --checkpoint runs/espcn_4x/best.pt --output runs/espcn_4x/benchmark.csv
python ESPCN/visualize_espcn.py --pairs Data --checkpoint runs/espcn_4x/best.pt --output runs/espcn_4x/comparisons.png
```

The benchmark CSV identifies each held-out image by filename. When SRCNN folders define the image pool, PSNR uses luminance and excludes eight pixels from each edge. With recovered ESPCN-only folders or an NPZ file, PSNR uses RGB over the full image. RGB SSIM is reported separately. The recovered-data run is ESPCN-only and does not establish a head-to-head result. Compare quality on the same held-out filenames with the same metric protocol. Compare latency on the same device with the same precision, warmup count, and timing procedure.
