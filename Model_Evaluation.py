from sklearn.model_selection import train_test_split
import torch
import pathlib
import numpy as np
import cv2
from skimage.metrics import structural_similarity
from PIL import Image
from SRCNN.model import build_srcnn
from skimage.color import rgb2ycbcr


# ---- DIRECTORY PATHS -----
BASE_DIR = pathlib.Path(__file__).resolve().parent
SRCNN_WEIGHTS  = BASE_DIR / 'SRCNN' / 'Models' / 'srcnn_best.pth'

SRCNN_DATA = BASE_DIR / 'Data' / 'SRCNN'
ESPCN_DATA = BASE_DIR / 'Data' / 'ESPCN'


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
    return rgb2ycbcr(img)[..., 0]

# ----- LOAD DATA -----

y_path = SRCNN_DATA / 'hr'
X_path = SRCNN_DATA / 'lr' /'x4'

# Only keep pairs where both HR and LR images exist and are the same size (800, 1200)
names = sorted(p.name for p in y_path.glob('*.jpg'))
names = [n for n in names if size(y_path / n) == size(X_path / n) == (800, 1200)]
print("Pairs kept:", len(names))


X = np.stack([np.asarray(Image.open(X_path / n).convert('RGB')) for n in names])
y = np.stack([np.asarray(Image.open(y_path / n).convert('RGB')) for n in names])

# Split the dataset into training and testing sets
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# ---- EVALUATE MODELS -----
Model_PSNR_values = []
Model_SSIM_values = []
Model_Latency_values = []

Bicubic_PSNR_values = []
Bicubic_SSIM_values = []

# Warm up
with torch.no_grad():
    dummy = torch.zeros(1, 1, *X_test[0].shape[:2], device=device)
    for _ in range(3):
        model(dummy)
torch.cuda.synchronize()


for name, lr_img, hr_img in zip(names, X_test, y_test):
    # Convert images to Y channel
    lr_y = cv2.cvtColor(lr_img, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32) / 255.0
    hr_y = cv2.cvtColor(hr_img, cv2.COLOR_RGB2YCrCb)[:, :, 0]


    # ----- EVALUATE MODEL -----
    # Convert to torch tensors and add batch dimension
    lr_tensor = torch.from_numpy(lr_y)[None, None].to(device)

    # Inference
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        start.record()
        sr_tensor = model(lr_tensor)
        end.record()
    torch.cuda.synchronize()

    # Back to a uint8 (H, W) array
    sr_y = (sr_tensor[0, 0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

    # Unpadded convs make the output smaller; crop HR to the matching center region
    b = (hr_y.shape[0] - sr_y.shape[0]) // 2
    hr_crop = hr_y[b:b + sr_y.shape[0], b:b + sr_y.shape[1]]

    # Both arrays are uint8 in [0, 255], so the metrics use the same scale
    Model_PSNR_values.append(cv2.PSNR(hr_crop, sr_y))
    Model_SSIM_values.append(structural_similarity(hr_crop, sr_y, data_range=255))
    Model_Latency_values.append(start.elapsed_time(end))  # milliseconds


    # ----- EVALUATE BICUBIC INTERPOLATION -----
    Bicubic_PSNR_values.append(cv2.PSNR(lr_img, hr_img))
    y_bic = to_y(lr_img)
    y_hr  = to_y(hr_img)
    Bicubic_SSIM_values.append(structural_similarity(y_bic, y_hr, data_range=255))




# ----- VISUALIZE RESULTS -----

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

macs = count_macs(model, (1, 1, 800, 1200), device)

results = [
    f"Mean PSNR: {np.mean(Model_PSNR_values):.2f} dB",
    f"Mean SSIM: {np.mean(Model_SSIM_values):.4f}",
    f"Median Latency: {np.median(Model_Latency_values):.2f} ms",
    f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}",
    f"Estimated MACs: {macs / 1e9:.3f} G per 800x1200 input image",
]
print("\n".join(results))

RESULTS_DIR = BASE_DIR / 'SRCNN' / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / 'SRCNN_Evaluation_Report.txt').write_text("\n".join(results) + "\n")

results = [
    f"\nMean PSNR: {np.mean(Bicubic_PSNR_values):.2f} dB",
    f"Mean SSIM: {np.mean(Bicubic_SSIM_values):.4f}",
]
print("\n".join(results))

(RESULTS_DIR / 'Bicubic_Evaluation_Report.txt').write_text("\n".join(results) + "\n")











