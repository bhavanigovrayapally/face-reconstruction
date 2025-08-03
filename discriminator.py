import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1, use_spectral_norm=True):
        super(ConvBlock, self).__init__()
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        if use_spectral_norm:
            conv = spectral_norm(conv)

        self.block = nn.Sequential(
            conv,
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class GlobalDiscriminator(nn.Module):
    def __init__(self, config, in_channels=3):
        super(GlobalDiscriminator, self).__init__()
        base_features = config.DISCRIMINATOR_FEATURES
        use_sn = config.USE_SPECTRAL_NORM

        self.layers = nn.Sequential(
            # Input: 256x256
            ConvBlock(in_channels, base_features, use_spectral_norm=use_sn),  # 128x128
            ConvBlock(base_features, base_features * 2, use_spectral_norm=use_sn),  # 64x64
            ConvBlock(base_features * 2, base_features * 4, use_spectral_norm=use_sn),  # 32x32
            ConvBlock(base_features * 4, base_features * 8, use_spectral_norm=use_sn),  # 16x16
            ConvBlock(base_features * 8, base_features * 8, use_spectral_norm=use_sn),  # 8x8
            nn.Conv2d(base_features * 8, 1, 4, 1, 0)  # 1x1
        )

    def forward(self, x):
        return self.layers(x)

class LocalDiscriminator(nn.Module):
    def __init__(self, config, in_channels=3):
        super(LocalDiscriminator, self).__init__()
        base_features = config.DISCRIMINATOR_FEATURES
        use_sn = config.USE_SPECTRAL_NORM

        self.layers = nn.Sequential(
            # Input: patches (e.g., 128x128)
            ConvBlock(in_channels, base_features, use_spectral_norm=use_sn),  # 64x64
            ConvBlock(base_features, base_features * 2, use_spectral_norm=use_sn),  # 32x32
            ConvBlock(base_features * 2, base_features * 4, use_spectral_norm=use_sn),  # 16x16
            ConvBlock(base_features * 4, base_features * 8, use_spectral_norm=use_sn),  # 8x8
            nn.Conv2d(base_features * 8, 1, 4, 1, 0)  # 1x1
        )

    def forward(self, x):
        return self.layers(x)

class Discriminator(nn.Module):
    def __init__(self, config):
        super(Discriminator, self).__init__()
        self.global_discriminator = GlobalDiscriminator(config)
        self.local_discriminator = LocalDiscriminator(config)

    def forward(self, x):
        # Global discrimination
        global_out = self.global_discriminator(x)

        # Local discrimination (extract random patches)
        batch_size, channels, height, width = x.size()
        patch_size = min(128, height // 2, width // 2)

        # Extract random patches for local discrimination
        patches = []
        for i in range(batch_size):
            # Random patch coordinates
            start_h = torch.randint(0, height - patch_size + 1, (1,)).item()
            start_w = torch.randint(0, width - patch_size + 1, (1,)).item()
            patch = x[i:i+1, :, start_h:start_h+patch_size, start_w:start_w+patch_size]
            patches.append(patch)

        local_input = torch.cat(patches, dim=0)
        local_out = self.local_discriminator(local_input)

        return global_out, local_out
