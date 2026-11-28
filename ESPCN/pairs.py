"""Load the prepared LR/HR pairs."""
from pathlib import Path
import numpy as np


def read_pairs(path: str | Path, split: str, scale: int):
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'Invalid split: {split}')
    # The NPZ should contain separate LR and HR arrays for each split
    with np.load(path, allow_pickle=False) as z:
        keys = (f'{split}_lr', f'{split}_hr')
        absent = [key for key in keys if key not in z]
        if absent:
            raise ValueError(f'{path} missing keys: {absent}; found {z.files}')
        lr, hr = (np.asarray(z[key], dtype=np.float32) for key in keys)
    if lr.ndim != 4 or hr.ndim != 4 or lr.shape[0] == 0 or lr.shape[0] != hr.shape[0]:
        raise ValueError(f'{split}: require nonempty matching NCHW arrays')
    if lr.shape[1] != 3 or hr.shape[1] != 3:
        raise ValueError(f'{split}: expected RGB channels first, NCHW')
    # Make sure the images match the upscale factor
    if hr.shape[2:] != (lr.shape[2] * scale, lr.shape[3] * scale):
        raise ValueError(f'{split}: HR dimensions must be {scale}x LR dimensions')
    if min(lr.shape[2:]) < 1:
        raise ValueError('Image width/height must be nonzero')
    for name, a in ((f'{split}_lr', lr), (f'{split}_hr', hr)):
        if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
            raise ValueError(f'{name} must contain finite values in [0,1]')
    return np.ascontiguousarray(lr), np.ascontiguousarray(hr)
