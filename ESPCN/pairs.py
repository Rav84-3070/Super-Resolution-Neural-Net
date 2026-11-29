
"""Load paired LR and HR images."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def read_pairs(path: str | Path, split: str, scale: int):
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'Invalid split: {split}')
    # Read both arrays from one file so the image pairs stay aligned
    with np.load(path, allow_pickle=False) as data:
        keys = (f'{split}_lr', f'{split}_hr')
        absent = [key for key in keys if key not in data]
        if absent:
            raise ValueError(f'{path} missing {absent}; found {data.files}')
        lr, hr = (np.asarray(data[key], dtype=np.float32) for key in keys)
    if lr.ndim != 4 or hr.ndim != 4 or lr.shape[0] == 0 or lr.shape[0] != hr.shape[0]:
        raise ValueError(f'{split}: require nonempty matching NCHW arrays')
    if lr.shape[1] != 3 or hr.shape[1] != 3:
        raise ValueError(f'{split}: expected RGB channels first, NCHW')
    # HR dimensions should be the scale factor times the LR dimensions
    if hr.shape[2:] != (lr.shape[2] * scale, lr.shape[3] * scale):
        raise ValueError(f'{split}: HR dimensions must be {scale}x LR dimensions')
    for name, array in ((f'{split}_lr', lr), (f'{split}_hr', hr)):
        if not np.isfinite(array).all() or (array < 0).any() or (array > 1).any():
            raise ValueError(f'{name} must contain finite values in [0,1]')
    return np.ascontiguousarray(lr), np.ascontiguousarray(hr)


class FolderPairs:
    """Load matching ESPCN images using the available source-image split."""

    def __init__(self, root, split, scale):
        import cv2

        root = Path(root)
        source_hr = root / 'SRCNN' / 'hr'
        source_lr = root / 'SRCNN' / 'lr' / 'x4'
        self.split_source = 'SRCNN'
        if not source_hr.is_dir() or not source_lr.is_dir():
            source_hr = root / 'ESPCN' / 'hr'
            source_lr = root / 'ESPCN' / 'lr' / 'x4'
            self.split_source = 'ESPCN'
        if not source_hr.is_dir() or not source_lr.is_dir():
            raise ValueError(f'{root}: expected paired HR and LR JPEG folders')
        if scale != 4:
            raise ValueError('Folder pairs currently support 4x images')

        def is_target_size(path):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Cannot read {path}')
            return image.shape[:2] == (800, 1200)

        names = sorted(path.name for path in source_hr.glob('*.jpg'))
        names = np.array([name for name in names
                          if is_target_size(source_hr / name) and (source_lr / name).is_file()])
        # Apply the seeded 80/20 split, then reserve validation images from the training pool
        test_count = int(np.ceil(0.2 * len(names)))
        order = np.random.RandomState(42).permutation(len(names))
        test_names = names[order[:test_count]]
        pool = names[order[test_count:]]
        if len(pool) < 2 or not len(test_names):
            raise ValueError('Need eligible images for train, validation, and test')
        val_count = int(np.ceil(0.1 * len(pool)))
        self.names = {'train': pool[val_count:], 'val': pool[:val_count], 'test': test_names}[split]
        self.lr, self.hr = root / 'ESPCN' / 'lr' / 'x4', root / 'ESPCN' / 'hr'
        self.cv2 = cv2
        for name in self.names:
            if not (self.lr / name).is_file() or not (self.hr / name).is_file():
                raise ValueError(f'{name} has no matching ESPCN pair')

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        lr = self.cv2.imread(str(self.lr / name))
        hr = self.cv2.imread(str(self.hr / name))
        if lr is None or hr is None or lr.shape[:2] != (200, 300) or hr.shape[:2] != (800, 1200):
            raise ValueError(f'{name}: expected readable 200x300 LR and 800x1200 HR images')
        return tuple(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255
                     for image in (lr, hr))


def pair_dataset(path, split, scale):
    if Path(path).is_dir():
        return FolderPairs(path, split, scale)
    lr, hr = read_pairs(path, split, scale)
    return list(zip(lr, hr))
