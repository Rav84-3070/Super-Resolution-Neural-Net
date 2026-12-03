from time import perf_counter

from sklearn.model_selection import train_test_split
import torch
import pathlib
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from PIL import Image
from SRCNN.srcnn import build_srcnn
from skimage.color import rgb2ycbcr


# ---- DIRECTORY PATHS -----
BASE_DIR = pathlib.Path(__file__).resolve().parent
SRCNN_WEIGHTS  = BASE_DIR / 'SRCNN' / 'Models' / 'srcnn_best.pth'

SRCNN_DATA = BASE_DIR / 'Data' / 'SRCNN'
ESPCN_DATA = BASE_DIR / 'Data' / 'ESPCN'

# ----- EVALUATION SETTINGS -----
PAD = 8
WARMUP = 5
REPEATS = 20 

# ----- CHECK GPU -----
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)


# ----- LOAD MODEL -----
# Loading SRCNN model
model = build_srcnn().to(device)
model.load_state_dict(torch.load(SRCNN_WEIGHTS, map_location=device))
model.eval()


# ----- HELPER FUNCTIONS -----
def size(path):
    return cv2.imread(str(path)).shape[:2]

def to_y(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[:, :, 0] / 255.0

def sync(device):
    """Wait for queued GPU work to finish so the clock reads real compute time."""
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()

def merge_y(bicubic_rgb, sr_y):
    """Combine SRCNN's Y with the bicubic image's colour (Cr, Cb); return float RGB in [0, 1]."""
    ycrcb = cv2.cvtColor(bicubic_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2YCrCb)
    ycrcb[:, :, 0] = sr_y
    return np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), 0, 1)


# ----- LOAD DATA -----
y_path = SRCNN_DATA / 'hr'
X_path = SRCNN_DATA / 'lr' /'x4'

# Only keep pairs where both HR and LR images exist and are the same size (800, 1200)
names = sorted(p.name for p in y_path.glob('*.jpg'))
names = [n for n in names if size(y_path / n) == size(X_path / n) == (800, 1200)]
print("Pairs kept:", len(names))


# Only load the test set for evaluation
_, test_images = train_test_split(names, test_size=0.2, random_state=42)

X_test = [np.asarray(Image.open(X_path / n).convert('RGB')) for n in test_images]
y_test = [np.asarray(Image.open(y_path / n).convert('RGB')) for n in test_images]
print("Test images:", len(test_images))


# ---- EVALUATE MODELS -----
Model_PSNR_values = []
Model_SSIM_values = []
Model_Latency_values = []

Bicubic_PSNR_values = []
Bicubic_SSIM_values = []

with torch.inference_mode():
    for name, lr_img, hr_img in zip(names, X_test, y_test):
        # Convert images to Y channel
        lr_y = to_y(lr_img).astype(np.float32)
        lr_y_padded = np.pad(lr_y, PAD, mode='reflect')


        hr_rgb = hr_img.astype(np.float64) / 255.0


        # ----- EVALUATE MODEL -----
        # Convert to torch tensors and add batch dimension
        lr_tensor = torch.from_numpy(lr_y_padded)[None, None].to(device)

        # Warm up GPU to avoid startup overhead in timing
        for _ in range(WARMUP):
            model(lr_tensor)
        sync(device)

        # Time several passes and keep the median
        durations = []
        for _ in range(REPEATS):
            sync(device)
            start = perf_counter()
            sr_tensor = model(lr_tensor)
            sync(device)
            durations.append(1000 * (perf_counter() - start))  # milliseconds

        # Keep predictions as floats
        sr_y = sr_tensor[0, 0].clamp(0, 1).cpu().numpy().astype(np.float64)

        assert sr_y.shape == lr_y.shape, f"{name}: output {sr_y.shape} vs image {lr_y.shape}; adjust PAD"

        # SRCNN only predicts Y, so the colour channels come from the bicubic image
        sr_rgb = merge_y(lr_img, sr_y).astype(np.float64)

        # RGB, full image, data_range=1, same as the ESPCN script
        Model_PSNR_values.append(peak_signal_noise_ratio(hr_rgb, sr_rgb, data_range=1))
        Model_SSIM_values.append(structural_similarity(hr_rgb, sr_rgb, data_range=1, channel_axis=2))
        Model_Latency_values.append(np.median(durations))


        # ----- EVALUATE BICUBIC INTERPOLATION -----
        # lr_img is already bicubic-upscaled to HR size; score it the same way
        bic_rgb = lr_img.astype(np.float64) / 255.0
        Bicubic_PSNR_values.append(peak_signal_noise_ratio(hr_rgb, bic_rgb, data_range=1))
        Bicubic_SSIM_values.append(structural_similarity(hr_rgb, bic_rgb, data_range=1, channel_axis=2))



# ----- REPORT RESULTS -----

def count_macs(model, input_shape, device):
    """Return MACs for one forward pass of an input with shape (1, C, H, W)."""
    macs = [0]
    def conv_hook(m, inp, out):
        macs[0] += m.weight[0].numel() * out.numel()  # (C_in/groups · k · k) per output value
    hooks = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    with torch.no_grad():
        model(torch.zeros(input_shape, device=device))
    for h in hooks:
        h.remove()
    return macs[0]

macs = count_macs(model, (1, 1, 800 + 2 * PAD, 1200 + 2 * PAD), device)

results = [
    f"Test images: {len(test_images)}",
    f"Device: {device}",
    f"PSNR/SSIM protocol: RGB, full image (SRCNN Y + bicubic colour)",
    f"Mean PSNR: {np.mean(Model_PSNR_values):.2f} dB",
    f"Mean SSIM: {np.mean(Model_SSIM_values):.4f}",
    f"Median Latency: {np.median(Model_Latency_values):.2f} ms "
    f"(median of {REPEATS} runs per image, {WARMUP} warmups)",
    f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}",
    f"Estimated MACs: {macs / 1e9:.3f} G per 800x1200 image (input reflect-padded by {PAD} px)",
]
print("\n".join(results))

RESULTS_DIR = BASE_DIR / 'SRCNN' / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / 'SRCNN_Evaluation_Report.txt').write_text("\n".join(results) + "\n")

results = [
    f"\nTest images: {len(test_images)}",
    f"PSNR/SSIM protocol: RGB, full image",
    f"Mean PSNR: {np.mean(Bicubic_PSNR_values):.2f} dB",
    f"Mean SSIM: {np.mean(Bicubic_SSIM_values):.4f}",
]
print("\n".join(results))

(RESULTS_DIR / 'Bicubic_Evaluation_Report.txt').write_text("\n".join(results) + "\n")











