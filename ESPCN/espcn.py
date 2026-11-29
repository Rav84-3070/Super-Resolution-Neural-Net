"""ESPCN model for image upscaling."""
from torch import Tensor, nn


class ESPCN(nn.Module):


    def __init__(self, scale: int = 4, channels: int = 3, hidden: int = 64):
        super().__init__()
        if not isinstance(scale, int) or scale < 2:
            raise ValueError('scale must be an integer >= 2')
        if not isinstance(hidden, int) or hidden < 2:
            raise ValueError('hidden must be an integer >= 2')
        if channels != 3:
            raise ValueError('This implementation expects RGB images (3 channels)')
        self.scale, self.channels, self.hidden = scale, channels, hidden
        #extracts features on the small image so most of the work happens before upscaling
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.Conv2d(hidden, hidden // 2, kernel_size=3, padding=1),
            nn.Tanh(),
            # Each LR pixel needs r*r output values for each of the three RGB channels
            nn.Conv2d(hidden // 2, channels * scale**2, kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


if __name__ == '__main__':
    import torch
    # Check that pixel shuffle makes the image r times wider and taller
    for r in (2, 4, 6):
        net = ESPCN(scale=r)
        out = net(torch.rand(2, 3, 12, 16))
        assert out.shape == (2, 3, 12 * r, 16 * r)
        print(f'{r}x: output shape {tuple(out.shape)}, params {sum(p.numel() for p in net.parameters()):,}')
