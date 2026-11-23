import pathlib

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCALE = 4
IMAGE_ID = '11'

BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
LR_PATH = BASE_DIR / 'Data' / 'SRCNN' / 'lr' / f'x{SCALE}' / f'{IMAGE_ID}.jpg'
HR_PATH = BASE_DIR / 'Data' / 'SRCNN' / 'hr' / f'{IMAGE_ID}.jpg'
OUTPUT_DIR = BASE_DIR / 'Results'
SR_PATH = OUTPUT_DIR / f'{IMAGE_ID}_srcnn.jpg'


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_rgb(path):
    """Read an image as RGB uint8, failing loudly if the path is wrong."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'Could not read image: {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_y(img_rgb):
    """Luminance (Y of YCrCb) as float64 in [0, 255]."""
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float64)


def psnr_y(img, ref, shave=0):
    """PSNR on the Y channel, ignoring `shave` border pixels (SR convention)."""
    a, b = to_y(img), to_y(ref)
    if shave:
        a, b = a[shave:-shave, shave:-shave], b[shave:-shave, shave:-shave]
    mse = np.mean((a - b) ** 2)
    return float('inf') if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def error_map(img, ref):
    """Per-pixel absolute error, averaged over colour channels."""
    return np.abs(img.astype(np.float64) - ref.astype(np.float64)).mean(axis=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lr = load_rgb(LR_PATH)
    hr = load_rgb(HR_PATH)
    sr = load_rgb(SR_PATH)

    lr_h, lr_w = lr.shape[:2]
    hr_h, hr_w = hr.shape[:2]

    if abs(lr_h - hr_h) < SCALE and abs(lr_w - hr_w) < SCALE:
        # Dataset stores LR already upscaled to (roughly) HR size, which is common
        # for SRCNN data. A few pixels' difference comes from rounding when an HR
        # dimension isn't divisible by SCALE; the extra pixels are at the
        # bottom/right, so the top-left corners line up.
        print(f'Note: LR image {(lr_h, lr_w)} is already upscaled to about the HR size '
              f'{(hr_h, hr_w)}; using it directly as the bicubic baseline.')
        bicubic = lr
    else:
        ratio_h, ratio_w = hr_h / lr_h, hr_w / lr_w
        if abs(ratio_h - SCALE) > 0.5 or abs(ratio_w - SCALE) > 0.5:
            raise ValueError(
                f'LR size {(lr_h, lr_w)} and HR size {(hr_h, hr_w)} do not match '
                f'SCALE={SCALE} (ratio is about {ratio_h:.2f} x {ratio_w:.2f}). '
                f'Check the paths or the SCALE setting.')
        # Trim HR to an exact multiple of the LR size so the two line up pixel-for-pixel.
        hr = hr[:lr_h * SCALE, :lr_w * SCALE]
        # Bicubic upscale of LR: this is both SRCNN's input and the baseline to beat.
        bicubic = cv2.resize(lr, (lr_w * SCALE, lr_h * SCALE), interpolation=cv2.INTER_CUBIC)

    # Align everything in the bicubic image's coordinate frame. HR shares its
    # top-left corner. SRCNN was fed the bicubic image, so its output is either
    # the same size (padded convs) or smaller by an equal margin on each side
    # (no padding), i.e. centred within the bicubic frame.
    bh, bw = bicubic.shape[:2]
    oy, ox = (bh - sr.shape[0]) // 2, (bw - sr.shape[1]) // 2
    if oy < 0 or ox < 0:
        raise ValueError(f'SRCNN output {sr.shape[:2]} is larger than its input '
                         f'{(bh, bw)}; check SR_PATH.')
    y1 = min(bh, hr.shape[0], oy + sr.shape[0])
    x1 = min(bw, hr.shape[1], ox + sr.shape[1])

    original_shapes = (hr.shape[:2], bicubic.shape[:2], sr.shape[:2])
    hr = hr[oy:y1, ox:x1]
    bicubic = bicubic[oy:y1, ox:x1]
    sr = sr[:y1 - oy, :x1 - ox]
    if any(s != hr.shape[:2] for s in original_shapes):
        print(f'Note: cropped HR {original_shapes[0]}, bicubic {original_shapes[1]} and '
              f'SRCNN {original_shapes[2]} to a common aligned region of {hr.shape[:2]}.')

    # Metrics
    psnr_bic = psnr_y(bicubic, hr, shave=SCALE)
    psnr_sr = psnr_y(sr, hr, shave=SCALE)
    print(f'PSNR (Y channel)  bicubic: {psnr_bic:.2f} dB   '
          f'SRCNN: {psnr_sr:.2f} dB   gain: {psnr_sr - psnr_bic:+.2f} dB')

    # Error maps. Raw absdiff images are nearly black, so show them as heatmaps
    # with a shared colour scale (99th percentile keeps outliers from washing it out).
    err_bic = error_map(bicubic, hr)
    err_sr = error_map(sr, hr)
    err_max = np.percentile(np.concatenate([err_bic.ravel(), err_sr.ravel()]), 99)

    gain = err_bic - err_sr                      # positive = SRCNN closer to HR
    gain_max = max(np.percentile(np.abs(gain), 99), 1e-6)

    # Figure
    panels = [
        (bicubic, f'Bicubic ×{SCALE}  ({psnr_bic:.2f} dB)', None),
        (sr, f'SRCNN  ({psnr_sr:.2f} dB)', None),
        (hr, 'Ground truth (HR)', None),
        (err_bic, '|Bicubic − HR|', dict(cmap='inferno', vmin=0, vmax=err_max)),
        (err_sr, '|SRCNN − HR|', dict(cmap='inferno', vmin=0, vmax=err_max)),
        (gain, 'Error reduction (blue = SRCNN better)',
         dict(cmap='RdBu', vmin=-gain_max, vmax=gain_max)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (img, title, style) in zip(axes.flat, panels):
        im = ax.imshow(img, **(style or {}))
        ax.set_title(title)
        ax.axis('off')
        if style is not None:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f'Image {IMAGE_ID}, ×{SCALE} super-resolution', fontsize=14)
    fig.tight_layout()

    out_path = OUTPUT_DIR / f'{IMAGE_ID}_comparison.png'
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()