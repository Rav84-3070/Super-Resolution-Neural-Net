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
from pairs import read_pairs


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
    lr, hr = read_pairs(args.pairs, 'test', ckpt['scale'])
    if min(hr.shape[2:]) < 7:
        p.error('SSIM requires test images at least 7x7 pixels')
    # Run the model on the held-out test images
    rows = []
    with torch.inference_mode():
        for i in range(len(lr)):
            x = torch.from_numpy(lr[i:i+1]).to(device)
            target = hr[i].transpose(1, 2, 0)
            # Warm up first so the first pass does not affect timing
            for _ in range(args.warmup):
                model(x)
            sync(device)
            durations = []
            # Time repeated forward passes and use the median
            for _ in range(args.repeats):
                sync(device)
                start = perf_counter()
                result = model(x)
                sync(device)
                durations.append(1000 * (perf_counter() - start))
            pred = result[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
            # Quality is measured against the original HR image
            rows.append({'sample': i, 'method': 'ESPCN', 'scale': ckpt['scale'],
                         'psnr_db': float(peak_signal_noise_ratio(target, pred, data_range=1)),
                         'ssim': float(structural_similarity(target, pred, data_range=1, channel_axis=2)),
                         'median_ms': float(np.median(durations))})
    # Keep per-image values as well as a summary
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {'method': 'ESPCN', 'scale': int(ckpt['scale']), 'device': str(device),
               'test_count': len(rows), 'repeats_per_image': args.repeats, 'warmup_per_image': args.warmup,
               'parameters': sum(p.numel() for p in model.parameters()),
               'conv_macs_per_image': conv_macs(model, lr.shape[2], lr.shape[3]),
               'lr_shape_chw': list(lr.shape[1:]), 'hr_shape_chw': list(hr.shape[1:]),
               'mean_psnr_db': float(np.mean([r['psnr_db'] for r in rows])),
               'mean_ssim': float(np.mean([r['ssim'] for r in rows])),
               'median_image_latency_ms': float(np.median([r['median_ms'] for r in rows]))}
    target.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'Saved per-image results: {target}')


if __name__ == '__main__':
    main()
