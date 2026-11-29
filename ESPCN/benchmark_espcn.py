
"""Test ESPCN reconstruction quality and inference speed."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from espcn import ESPCN
from pairs import FolderPairs, pair_dataset


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()


def get_model(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = ESPCN(scale=int(ckpt['scale']), channels=int(ckpt['channels']), hidden=int(ckpt['hidden']))
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device).eval(), ckpt


def conv_macs(model, lr_height, lr_width):
    """Estimate convolution multiply-accumulate operations."""
    total, h, w = 0, lr_height, lr_width
    for layer in model.net:
        if isinstance(layer, torch.nn.Conv2d):
            kh, kw = layer.kernel_size
            ph, pw = layer.padding
            sh, sw = layer.stride
            dh, dw = layer.dilation
            h = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
            w = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
            total += h * w * layer.out_channels * (layer.in_channels // layer.groups) * kh * kw
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', default='runs/espcn_benchmark.csv')
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')
    args = p.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        p.error('warmup must be >= 0 and repeats >= 1')
    chosen = ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    if chosen == 'cuda' and not torch.cuda.is_available() or chosen == 'mps' and not torch.backends.mps.is_available():
        p.error(f'{chosen} requested but unavailable')
    device = torch.device(chosen)
    model, ckpt = get_model(args.checkpoint, device)
    pairs = pair_dataset(args.pairs, 'test', ckpt['scale'])
    first_lr, first_hr = pairs[0]
    srcnn_comparison = isinstance(pairs, FolderPairs) and pairs.split_source == 'SRCNN'
    if min(first_hr.shape[1:]) < 7:
        p.error('SSIM requires test images at least 7x7 pixels')
    # Use the held-out images once the best checkpoint has been picked
    rows = []
    with torch.inference_mode():
        for i, (lr, hr) in enumerate(pairs):
            x = torch.from_numpy(lr[None]).to(device)
            target = hr.transpose(1, 2, 0)
            # Run a few warmup passes so GPU startup does not affect timing
            for _ in range(args.warmup):
                model(x)
            sync(device)
            durations = []
            # Wait for each GPU pass to finish before reading the clock
            for _ in range(args.repeats):
                sync(device)
                start = perf_counter()
                result = model(x)
                sync(device)
                durations.append(1000 * (perf_counter() - start))
            pred = result[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
            # Compare each prediction against its matching HR image
            sample = i
            psnr_target, psnr_pred = target, pred
            if srcnn_comparison:
                import cv2
                sample = pairs.names[i]
                target_rgb = np.rint(target * 255).astype(np.uint8)
                psnr_target = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2YCrCb)[8:-8, 8:-8, 0] / 255.0
                # Keep the predicted Y values as floats, like Rafael does for SRCNN
                psnr_pred = (0.299 * pred[:, :, 0] + 0.587 * pred[:, :, 1] + 0.114 * pred[:, :, 2])[8:-8, 8:-8]
            rows.append({'sample': sample, 'method': 'ESPCN', 'scale': ckpt['scale'],
                         'psnr_db': float(peak_signal_noise_ratio(psnr_target, psnr_pred, data_range=1)),
                         'ssim': float(structural_similarity(target, pred, data_range=1, channel_axis=2)),
                         'median_ms': float(np.median(durations))})
    # Save each image’s scores so we can check where the model struggles
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {'method': 'ESPCN', 'scale': int(ckpt['scale']), 'device': str(device),
               'test_count': len(rows), 'repeats_per_image': args.repeats, 'warmup_per_image': args.warmup,
               'parameters': sum(p.numel() for p in model.parameters()),
               'conv_macs_per_image': conv_macs(model, *first_lr.shape[1:]),
               'lr_shape_chw': list(first_lr.shape), 'hr_shape_chw': list(first_hr.shape),
               'psnr_protocol': 'Y, crop 8 px' if srcnn_comparison else 'RGB, full image',
               'ssim_protocol': 'RGB, full image',
               'mean_psnr_db': float(np.mean([r['psnr_db'] for r in rows])),
               'mean_ssim': float(np.mean([r['ssim'] for r in rows])),
               'median_image_latency_ms': float(np.median([r['median_ms'] for r in rows]))}
    target.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'Saved per-image results: {target}')


if __name__ == '__main__':
    main()
