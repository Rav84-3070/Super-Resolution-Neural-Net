import pathlib
import numpy as np
import cv2
import torch
import torch.nn as nn


BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
WEIGHTS = BASE_DIR / 'SRCNN' / 'Models' / 'srcnn_best.psth'
INPUT = BASE_DIR / 'Data' / 'SRCNN' / 'lr' / 'x4' / '11.jpg'   # a low-resolution colour image
OUTPUT_DIR = BASE_DIR / 'Results'
r = 4

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Rebuild the exact architecture used in training, then load the weights into it
model = nn.Sequential(
    nn.Conv2d(1, 64, kernel_size=9, padding=4), nn.ReLU(),
    nn.Conv2d(64, 32, kernel_size=5, padding=2), nn.ReLU(),
    nn.Conv2d(32, 1, kernel_size=5, padding=2),
).to(device)
model.load_state_dict(torch.load(WEIGHTS, map_location=device))
model.eval()

# SRCNN input
lr = cv2.imread(str(INPUT))

# Run the model on the Y channel only, as in training
ycrcb = cv2.cvtColor(lr, cv2.COLOR_BGR2YCrCb)
y = torch.from_numpy(ycrcb[:, :, 0].astype(np.float32) / 255.0)[None, None].to(device)  # (1, 1, H, W)
with torch.no_grad():
    sr_y = model(y).clamp(0, 1)
sr_y = (sr_y[0, 0].cpu().numpy() * 255).round().astype(np.uint8)

# Put the model's Y back with the bicubic colour channels, then convert to BGR
ycrcb[:, :, 0] = sr_y
sr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

# Save both so you can compare them side by side
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(OUTPUT_DIR / f"{INPUT.stem}_bicubic.jpg"), lr)
cv2.imwrite(str(OUTPUT_DIR / f"{INPUT.stem}_srcnn.jpg"), sr)
print("Saved results to", OUTPUT_DIR)