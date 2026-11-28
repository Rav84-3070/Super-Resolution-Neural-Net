# ESPCN

Code for the ESPCN part of our image super-resolution project. The initial focus is 4x upscaling.

## Files

- `espcn.py` - CNN model with pixel shuffle at the end.
- `train_espcn.py` - trains the model, keeps the best checkpoint, and plots training/validation loss.
- `benchmark_espcn.py` - measures PSNR, SSIM, and inference time; also reports parameter count and estimated convolution MACs.
- `visualize_espcn.py` - makes side-by-side images for the report.
- `pairs.py` - loads the prepared LR/HR arrays. This does not generate the dataset.

## Data format

The loader currently expects an `.npz` file with these keys:
`train_lr`, `train_hr`, `val_lr`, `val_hr`, `test_lr`, `test_hr`.

Arrays should be RGB, normalized to `[0, 1]`, and in `[N, 3, H, W]` order. HR height and width must be `scale` times the LR dimensions. The train/validation/test splits should be separated by original image. If the shared dataset is stored differently, `pairs.py` will need to be adjusted to match it.

## Running

```bash
pip install -r requirements.txt
python espcn.py
python train_espcn.py --pairs Data/pairs_4x.npz --scale 4 --epochs 20 --output runs/espcn_4x
python benchmark_espcn.py --pairs Data/pairs_4x.npz --checkpoint runs/espcn_4x/best.pt --output runs/espcn_4x/benchmark.csv
python visualize_espcn.py --pairs Data/pairs_4x.npz --checkpoint runs/espcn_4x/best.pt --output runs/espcn_4x/comparisons.png
```

The data path above is an example, not a confirmed path in the shared repository. Training settings can be changed with `--learning-rate`, `--batch-size`, and `--hidden`.

## Notes

The model uses three convolution layers on LR images, then pixel shuffle to produce the HR image. This is a simplified RGB implementation based on Shi et al. (2016), not an exact reproduction of the paper.

Training uses Adam and MSE. The training log calculates PSNR from overall validation MSE, while benchmarking calculates per-image PSNR and SSIM. The benchmark clips output pixels to `[0, 1]` and times forward passes only, excluding data loading. Compare against SRCNN using the same test images, resolution, and hardware.

The code has been checked with synthetic data. Results on the actual project dataset still need to be run.
