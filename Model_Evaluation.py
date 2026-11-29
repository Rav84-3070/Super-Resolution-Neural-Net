import torch
import pathlib
import numpy as np
from PIL import Image
from SRCNN.model import build_srcnn

# ---- DIRECTORY PATHS -----
BASE_DIR = pathlib.Path(__file__).resolve().parent
SRCNN_WEIGHTS  = BASE_DIR / 'SRCNN' / 'Models' / 'srcnn.pth'

SRCNN_TEST_DATA = BASE_DIR / 'Data' / 'SRCNN'
ESPCN_TEST_DATA = BASE_DIR / 'Data' / 'ESPCN'


# ----- CHECK GPU -----
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)


# ----- LOAD MODEL -----

# Loading SRCNN model
model = build_srcnn().to(device)
model.load_state_dict(torch.load(SRCNN_WEIGHTS, map_location=device))
model.eval()



# ----- LOAD DATA -----
SRCNN_lr = Image.open(SRCNN_TEST_DATA / 'lr').convert('YCbCr')
SRCNN_lr = np.asarray(SRCNN_lr)[:, :, 0]

SRCNN_hr = Image.open(SRCNN_TEST_DATA / 'hr').convert('YCbCr')
SRCNN_hr = np.asarray(SRCNN_hr)[:, :, 0]


# ---- EVALUATE MODELS -----








# ----- VISUALIZE RESULTS -----












