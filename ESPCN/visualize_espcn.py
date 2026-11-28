"""Plot the LR input, ESPCN prediction, and HR target side by side."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from benchmark_espcn import get_model
from pairs import read_pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--pairs', required=True)
    p.add_argument('--output', default='runs/espcn_examples.png')
    p.add_argument('--count', type=int, default=3)
    args = p.parse_args()
    if args.count < 1:
        p.error('--count must be positive')
    # Just making figures here, so use CPU
    device = torch.device('cpu')
    model, ckpt = get_model(args.checkpoint, device)
    lr, hr = read_pairs(args.pairs, 'test', ckpt['scale'])
    n = min(args.count, len(lr))
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.8*n), squeeze=False)
    with torch.inference_mode():
        for i in range(n):
            low = (lr[i].transpose(1, 2, 0) * 255).round().clip(0, 255).astype('uint8')
            actual = hr[i].transpose(1, 2, 0)
            # Resize LR for display so all three images have the same size
            image = Image.fromarray(low).resize((actual.shape[1], actual.shape[0]), resample=Image.Resampling.BICUBIC)
            prediction = model(torch.from_numpy(lr[i:i+1]))[0].clamp(0, 1).numpy().transpose(1, 2, 0)
            for ax, picture, title in zip(axes[i], (image, prediction, actual),
                                          ('LR (bicubic display)', 'ESPCN', 'HR target')):
                ax.imshow(picture)
                ax.set_title(f'Sample {i}: {title}')
                ax.axis('off')
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Save examples for the poster/report
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'Saved {n} test examples to {out}')


if __name__ == '__main__':
    main()
