"""Load the prepared LR/HR pairs."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def read_pairs(path: str | Path, split: str, scale: int):
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'Invalid split: {split}')
    # Read LR and HR from the same split so the images stay paired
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
    # The HR image should be r times larger than the LR image on both axes
    if hr.shape[2:] != (lr.shape[2] * scale, lr.shape[3] * scale):
        raise ValueError(f'{split}: HR dimensions must be {scale}x LR dimensions')
    if min(lr.shape[2:]) < 1:
        raise ValueError('Image width/height must be nonzero')
    for name, a in ((f'{split}_lr', lr), (f'{split}_hr', hr)):
        if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
            raise ValueError(f'{name} must contain finite values in [0,1]')
    return np.ascontiguousarray(lr), np.ascontiguousarray(hr)


class FolderPairs:
    """Load matching ESPCN images using the source split from SRCNN.py."""

    def __init__(self, root, split, scale):
        import cv2

        root = Path(root)
        source_hr = root / 'SRCNN' / 'hr'
        source_lr = root / 'SRCNN' / 'lr' / 'x4'
        if not source_hr.is_dir() or not source_lr.is_dir():
            raise ValueError(f'{root}: expected Data/SRCNN/hr and Data/SRCNN/lr/x4')
        if scale != 4:
            raise ValueError('The shared SRCNN comparison uses 4x images')

        def is_srcnn_size(path):
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError(f'Cannot read {path}')
            return img.shape[:2] == (800, 1200)

        names = sorted(p.name for p in source_hr.glob('*.jpg'))
        names = np.array([n for n in names
                          if is_srcnn_size(source_hr / n) and is_srcnn_size(source_lr / n)])
        # Use Rafael’s exact test split, then take validation images from the training pool
        test_count = int(np.ceil(0.2 * len(names)))
        order = np.random.RandomState(42).permutation(len(names))
        test = names[order[:test_count]]
        pool = names[order[test_count:]]
        if len(pool) < 2 or not len(test):
            raise ValueError('Need eligible SRCNN images for train, validation and test')
        val_count = int(np.ceil(0.1 * len(pool)))
        self.names = {'train': pool[val_count:], 'val': pool[:val_count], 'test': test}[split]
        self.lr = root / 'ESPCN' / 'lr' / 'x4'
        self.hr = root / 'ESPCN' / 'hr'
        self.cv2 = cv2
        for name in self.names:
            if not (self.lr / name).is_file() or not (self.hr / name).is_file():
                raise ValueError(f'Shared SRCNN image {name} has no matching ESPCN pair')

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        lr = self.cv2.imread(str(self.lr / name))
        hr = self.cv2.imread(str(self.hr / name))
        if lr is None or hr is None or lr.shape[:2] != (200, 300) or hr.shape[:2] != (800, 1200):
            raise ValueError(f'{name}: expected readable 200x300 LR and 800x1200 HR images')
        return tuple(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255
                     for img in (lr, hr))


def pair_dataset(path, split, scale):
    if Path(path).is_dir():
        return FolderPairs(path, split, scale)
    lr, hr = read_pairs(path, split, scale)
    return list(zip(lr, hr))
