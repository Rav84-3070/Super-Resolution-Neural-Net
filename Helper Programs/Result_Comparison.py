import pathlib

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCALE = 4
IMAGE_IDS = ['11', '30']

BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / 'Presentation Visuals'
HR_DIR = BASE_DIR / 'Data' / 'SRCNN' / 'hr'

METHODS = ['bicubic', 'srcnn', 'espcn']
RESULTS_PATH = OUTPUT_DIR / f'metrics_x{SCALE}.txt'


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


def shave(img, n):
    """Drop n border pixels on each side (standard SR evaluation convention)."""
    return img[n:-n, n:-n] if n else img


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return float('inf') if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    """SSIM (Wang et al. 2004): 11x11 Gaussian window, sigma 1.5, 'valid' region only."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / \
               ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(ssim_map.mean())


def evaluate(img, hr):
    """PSNR and SSIM on the Y channel after cropping to a common size and shaving borders."""
    h = min(img.shape[0], hr.shape[0])
    w = min(img.shape[1], hr.shape[1])
    a = shave(to_y(img[:h, :w]), SCALE)
    b = shave(to_y(hr[:h, :w]), SCALE)
    return psnr(a, b), ssim(a, b)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {m: [] for m in METHODS}

    lines = [
        f'x{SCALE} super-resolution: PSNR (dB) and SSIM vs. ground-truth HR',
        f'Computed on the Y channel of YCrCb, {SCALE}-pixel border shaved.',
        '',
        f'{"Image":<8}{"Method":<10}{"PSNR (dB)":>11}{"SSIM":>9}',
        '-' * 38,
    ]

    for image_id in IMAGE_IDS:
        hr = load_rgb(HR_DIR / f'{image_id}.jpg')
        for method in METHODS:
            img = load_rgb(OUTPUT_DIR / f'{image_id}_{method}.png')
            if abs(img.shape[0] - hr.shape[0]) >= SCALE or abs(img.shape[1] - hr.shape[1]) >= SCALE:
                raise ValueError(f'{image_id}_{method}: size {img.shape[:2]} does not match '
                                 f'HR {hr.shape[:2]}')
            p, s = evaluate(img, hr)
            results[method].append((p, s))
            lines.append(f'{image_id:<8}{method:<10}{p:>11.2f}{s:>9.4f}')
        lines.append('')

    lines.append('Average')
    lines.append('-' * 38)
    for method in METHODS:
        p = np.mean([r[0] for r in results[method]])
        s = np.mean([r[1] for r in results[method]])
        lines.append(f'{"":<8}{method:<10}{p:>11.2f}{s:>9.4f}')

    text = '\n'.join(lines) + '\n'
    RESULTS_PATH.write_text(text, encoding='utf-8')
    print(text)
    print(f'Saved {RESULTS_PATH}')


if __name__ == '__main__':
    main()