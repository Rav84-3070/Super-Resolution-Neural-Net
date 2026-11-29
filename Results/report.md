# ESPCN 4x T4 Run Report

## Run setup

- Model: ESPCN with pixel shuffle, scale factor 4, 64 hidden channels.
- Training: 20 epochs, batch size 4, learning rate 0.001, seed 42.
- Hardware: Tesla T4 with PyTorch 2.14.1+cu130 and CUDA 13.0.
- Split: 711 training, 80 validation, 198 held-out test images; 80/20 seeded test split with validation drawn from the remaining training pool.
- Best checkpoint: epoch 16 with validation MSE 0.00255199.

## Held-out ESPCN metrics

- Mean PSNR: 28.5303 dB (RGB, full image).
- Mean SSIM: 0.803787 (RGB, full image).
- Median per-image inference latency: 2.3939 ms on cuda; 5 warmup passes and median across 20 timed passes per image.
- Parameters: 37,200; estimated convolution MACs per LR image: 2,223,360,000.

## Artifacts

- `best.pt`: checkpoint selected by validation MSE.
- `latest.pt`: final epoch checkpoint.
- `history.csv` and `learning_curves.png`: epoch losses and curve.
- `benchmark.csv` and `benchmark.json`: per-image and aggregate test metrics.
- `comparisons.png`: three held-out LR, ESPCN, and HR comparison rows.
- `splits.json`, `config.json`, `hardware.json`: run and reproducibility metadata.

## SRCNN comparison limitation

The uploaded archive contains the recovered ESPCN image set but not Rafael's exact SRCNN held-out image names or trained SRCNN checkpoint. These are ESPCN-only results on the recovered split, not a head-to-head comparison. The reported ESPCN metrics use RGB full-image PSNR and RGB full-image SSIM. Re-run both models with Rafael's exact test names and metric settings before claiming comparative quality or latency.
