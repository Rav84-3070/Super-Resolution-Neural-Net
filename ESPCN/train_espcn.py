"""Train the ESPCN model on prepared image pairs."""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from espcn import ESPCN
from pairs import pair_dataset


def run_epoch(model, loader, device, optimizer=None):
    # Training and validation use the same forward pass. Only training updates the weights
    training = optimizer is not None
    model.train(training)
    total_squared_error, total_pixels = 0.0, 0
    with torch.set_grad_enabled(training):
        for lr, hr in loader:
            lr, hr = lr.to(device), hr.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(lr)
            # MSE = average squared difference between the prediction and the HR target
            loss = nn.functional.mse_loss(prediction, hr)
            if training:
                loss.backward()
                optimizer.step()
            total_squared_error += nn.functional.mse_loss(prediction.detach(), hr, reduction='sum').item()
            total_pixels += hr.numel()
    return total_squared_error / total_pixels


def write_plot(history, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = [row['epoch'] for row in history]
    ax.plot(epochs, [row['train_mse'] for row in history], label='Train MSE')
    ax.plot(epochs, [row['val_mse'] for row in history], label='Validation MSE')
    ax.set(xlabel='Epoch', ylabel='MSE', title='ESPCN learning curves')
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', required=True, help='Shared Data directory or prepared NPZ file')
    p.add_argument('--scale', type=int, choices=(2, 4, 6), default=4)
    p.add_argument('--max-pairs', type=int, help='Limit each split for a quick data check')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')
    p.add_argument('--output', default='runs/espcn_4x')
    args = p.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0 or not math.isfinite(args.learning_rate):
        p.error('epochs, batch size, and learning rate must be finite and positive')
    if args.hidden < 2:
        p.error('hidden must be >= 2')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device_type = ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device_type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    if device_type == 'mps' and not torch.backends.mps.is_available():
        p.error('MPS requested but unavailable')
    device = torch.device(device_type)
    # Read Rafael’s LR and HR pairs using the shared source-image split
    train_pairs = pair_dataset(args.pairs, 'train', args.scale)
    val_pairs = pair_dataset(args.pairs, 'val', args.scale)
    if args.max_pairs is not None:
        if args.max_pairs < 1:
            p.error('--max-pairs must be positive')
        train_pairs = Subset(train_pairs, range(min(len(train_pairs), args.max_pairs)))
        val_pairs = Subset(val_pairs, range(min(len(val_pairs), args.max_pairs)))
    train = DataLoader(train_pairs, batch_size=args.batch_size, shuffle=True)
    val = DataLoader(val_pairs, batch_size=args.batch_size)
    model = ESPCN(scale=args.scale, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps({**vars(args), 'device_used': str(device), 'train_count': len(train_pairs), 'val_count': len(val_pairs)}, indent=2))
    print(f'Device: {device}; {len(train_pairs)} training pairs, {len(val_pairs)} validation pairs')
    best = float('inf')
    history = []
    # Keep the weights from the epoch with the lowest validation MSE
    for n in range(1, args.epochs + 1):
        train_mse = run_epoch(model, train, device, optimizer)
        val_mse = run_epoch(model, val, device)
        approx_psnr = -10 * math.log10(max(val_mse, 1e-12))
        row = {'epoch': n, 'train_mse': train_mse, 'val_mse': val_mse,
               'val_psnr_from_global_mse_db': approx_psnr}
        history.append(row)
        print(f'Epoch {n}/{args.epochs}: train MSE {train_mse:.6f}; val MSE {val_mse:.6f}; global-MSE PSNR {approx_psnr:.2f} dB')
        if val_mse < best:
            best = val_mse
            torch.save({'state_dict': model.state_dict(), 'scale': args.scale, 'channels': 3,
                        'hidden': args.hidden, 'epoch': n, 'val_mse': val_mse}, out / 'best.pt')
    with (out / 'history.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    # Plot both losses so we can see when validation stops improving
    write_plot(history, out / 'learning_curves.png')
    print(f'Saved best checkpoint, config, history CSV, and learning curves in {out}')


if __name__ == '__main__':
    main()
