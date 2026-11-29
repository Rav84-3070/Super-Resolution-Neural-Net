# SRCNN/model.py
import torch.nn as nn

def build_srcnn():
    return nn.Sequential(
        nn.Conv2d(1, 64, kernel_size=9),
        nn.ReLU(),
        nn.Conv2d(64, 32, kernel_size=5),
        nn.ReLU(),
        nn.Conv2d(32, 1, kernel_size=5),
    )