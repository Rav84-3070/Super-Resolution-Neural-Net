import pathlib
import numpy as np
import cv2
import torch
import torch.nn as nn
from ESPCN.espcn import ESPCN


BASE_DIR = pathlib.Path(__file__).resolve().parent
SRCNN_WEIGHTS = BASE_DIR / 'SRCNN' / 'Models' / 'srcnn_best.pth'
ESPCN_WEIGHTS = BASE_DIR / 'ESPCN' / 'runs' / 'espcn_2000_epoch' / 'best.pt'
SRCNN_INPUT = BASE_DIR / 'Data' / 'SRCNN' / 'lr' / 'x4' / '30.jpg'   # a low-resolution colour image
ESPCN_INPUT = BASE_DIR / 'Data' / 'ESPCN' / 'lr' / 'x4' / '30.jpg'   # a low-resolution colour image
OUTPUT_DIR = BASE_DIR / 'Results'
r = 4

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----- SRCNN -----
# Rebuild the exact architecture used in training, then load the weights into it
srcnn = nn.Sequential(
    nn.Conv2d(1, 64, kernel_size=9, padding=4), nn.ReLU(),
    nn.Conv2d(64, 32, kernel_size=5, padding=2), nn.ReLU(),
    nn.Conv2d(32, 1, kernel_size=5, padding=2),
).to(device)
srcnn.load_state_dict(torch.load(SRCNN_WEIGHTS, map_location=device))
srcnn.eval()


# ---- ESPCN -----
# Rebuild the exact architecture used in training, then load the weights into it
ckpt = torch.load(ESPCN_WEIGHTS, map_location=device)
espcn = ESPCN(scale=ckpt["scale"], channels=ckpt["channels"], hidden=ckpt["hidden"]).to(device)
espcn.load_state_dict(ckpt["state_dict"])
espcn.eval()

# ----- SETTING UP INPUT DATA -----

# ----- Inputs -----
lr_SRCNN = cv2.imread(str(SRCNN_INPUT))
lr_ESPCN = cv2.imread(str(ESPCN_INPUT))
if lr_SRCNN is None:
    raise FileNotFoundError(SRCNN_INPUT)
if lr_ESPCN is None:
    raise FileNotFoundError(ESPCN_INPUT)

# BGR -> RGB for consistency with training
lr_SRCNN = cv2.cvtColor(lr_SRCNN, cv2.COLOR_BGR2RGB)
lr_ESPCN = cv2.cvtColor(lr_ESPCN, cv2.COLOR_BGR2RGB)

# SRCNN works on the Y channel; keep the full YCrCb array so Cr/Cb can be reused later
ycrcb_SRCNN = cv2.cvtColor(lr_SRCNN, cv2.COLOR_RGB2YCrCb)

# To tensors
x_SRCNN = torch.from_numpy(ycrcb_SRCNN[:, :, 0].astype(np.float32) / 255.0)[None, None].to(device)  # (1, 1, H, W)
x_ESPCN = torch.from_numpy(lr_ESPCN.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)   # (1, 3, h, w)


# ----- Run both models -----
with torch.no_grad():
    out_srcnn = srcnn(x_SRCNN).clamp(0, 1)   # (1, 1, H, W)  Y channel
    out_espcn = espcn(x_ESPCN).clamp(0, 1)   # (1, 3, rh, rw) RGB

# SRCNN: tensor -> uint8 Y, recombine with the bicubic Cr/Cb, convert to BGR for saving
srcnn_y = (out_srcnn[0, 0].cpu().numpy() * 255).round().astype(np.uint8)
ycrcb_SRCNN[:, :, 0] = srcnn_y
srcnn_output = cv2.cvtColor(ycrcb_SRCNN, cv2.COLOR_YCrCb2BGR)

# ESPCN: tensor -> uint8 RGB image (all 3 channels), convert to BGR for saving
espcn_rgb = (out_espcn[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
espcn_output = cv2.cvtColor(espcn_rgb, cv2.COLOR_RGB2BGR)

bicubic_output = cv2.cvtColor(lr_SRCNN, cv2.COLOR_RGB2BGR)

if espcn_output.shape != srcnn_output.shape:
    print(f"Warning: ESPCN output {espcn_output.shape} and SRCNN output {srcnn_output.shape} differ in size")


# ----- Save (PNG = lossless, so compression doesn't affect comparisons) -----
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
stem = SRCNN_INPUT.stem
cv2.imwrite(str(OUTPUT_DIR / f"{stem}_bicubic.png"), bicubic_output)
cv2.imwrite(str(OUTPUT_DIR / f"{stem}_srcnn.png"), srcnn_output)
cv2.imwrite(str(OUTPUT_DIR / f"{stem}_espcn.png"), espcn_output)

print("Saved results to", OUTPUT_DIR)