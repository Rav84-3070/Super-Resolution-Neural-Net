# ESPCN 4× Design and Results

**Run:** 20 epochs on Colab Tesla T4, Nov. 28, 2026. **Data:** recovered ESPCN image pairs.

## Design choices

- The ESPCN uses three RGB convolution layers (5×5, 3×3, 3×3), Tanh activations in the first two layers, and a final 4× pixel-shuffle. Pixel shuffle performs most feature extraction on the smaller LR grid and rearranges 48 output channels into a 4× RGB image.
- Adam (learning rate 0.001), batch size 4, MSE loss, and seed 42 provide a straightforward, reproducible training setup. The 64-channel hidden width balances model capacity and T4 runtime.
- A seeded 80/20 split held out test data; 10% of the remaining images formed validation. The best checkpoint is selected by validation MSE, keeping the test set out of model selection.
- Quality uses RGB full-image PSNR and SSIM for this recovered-data run. T4 latency uses 5 warmups and 20 synchronized passes per image.

## Results

| Measure | Result |
|---|---:|
| Train / validation / test | 711 / 80 / 198 images |
| Best checkpoint | Epoch 16; validation MSE 0.00255199 |
| Mean PSNR / SSIM | 28.5303 dB / 0.803787 (RGB, full image) |
| Median latency | 2.3939 ms per image on T4 |
| Parameters / estimated MACs | 37,200 / 2.22336 billion per LR image |

## Interpretation and comparison limits

These results show a completed ESPCN-only run on the recovered split. PSNR and SSIM measure reconstruction against each image's HR target; they do not establish that ESPCN outperforms SRCNN. Rafael's exact held-out filenames and trained SRCNN checkpoint were absent. Separate train and validation sets can be used for each model, but a fair quality comparison should score both models on the same held-out images with the same metric protocol. The current RGB full-image PSNR should not be directly compared with luminance-only, border-cropped SRCNN PSNR. For latency, benchmark both models on the same T4 with matching precision, image sizes, warmups, and timing repeats.

The run export includes best/latest checkpoints, history CSV, loss curve, benchmark CSV/JSON, comparison image, split manifest, and hardware/config metadata.
