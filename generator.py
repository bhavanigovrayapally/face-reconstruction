import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super(AttentionBlock, self).__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        attention = self.attention(x)
        return x * attention

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True):
        super(ConvBlock, self).__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class UpConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_bn=True):
        super(UpConvBlock, self).__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1)
        self.conv = ConvBlock(out_channels * 2, out_channels, use_bn=use_bn)

    def forward(self, x, skip_connection):
        x = self.upconv(x)
        # Ensure spatial dimensions match
        if x.size()[2:] != skip_connection.size()[2:]:
            x = F.interpolate(x, size=skip_connection.size()[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip_connection], dim=1)
        return self.conv(x)

class Generator(nn.Module):
    def __init__(self, config, in_channels=4, out_channels=3):  # 4 channels: RGB + mask
        super(Generator, self).__init__()
        self.config = config
        base_features = config.GENERATOR_FEATURES

        # Encoder
        self.enc1 = ConvBlock(in_channels, base_features, use_bn=False)
        self.enc2 = ConvBlock(base_features, base_features * 2)
        self.enc3 = ConvBlock(base_features * 2, base_features * 4)
        self.enc4 = ConvBlock(base_features * 4, base_features * 8)
        self.enc5 = ConvBlock(base_features * 8, base_features * 8)
        self.enc6 = ConvBlock(base_features * 8, base_features * 8)

        # Bottleneck with attention
        self.bottleneck = ConvBlock(base_features * 8, base_features * 8)
        if config.USE_ATTENTION:
            self.attention = AttentionBlock(base_features * 8)

        # Decoder
        self.dec6 = UpConvBlock(base_features * 8, base_features * 8)
        self.dec5 = UpConvBlock(base_features * 8, base_features * 8)
        self.dec4 = UpConvBlock(base_features * 8, base_features * 4)
        self.dec3 = UpConvBlock(base_features * 4, base_features * 2)
        self.dec2 = UpConvBlock(base_features * 2, base_features)

        # Final output layer
        self.final = nn.Sequential(
            nn.ConvTranspose2d(base_features, out_channels, 4, 2, 1),
            nn.Tanh()
        )

        # Max pooling for encoder
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, masked_image, mask):
        # Concatenate masked image and mask
        x = torch.cat([masked_image, mask], dim=1)

        # Encoder path
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        e5 = self.enc5(self.pool(e4))
        e6 = self.enc6(self.pool(e5))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool(e6))
        if self.config.USE_ATTENTION:
            bottleneck = self.attention(bottleneck)

        # Decoder path with skip connections
        d6 = self.dec6(bottleneck, e6)
        d5 = self.dec5(d6, e5)
        d4 = self.dec4(d5, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)

        # Final output
        output = self.final(d2)

        # Ensure spatial dimensions match input
        if output.size()[2:] != masked_image.size()[2:]:
            output = F.interpolate(output, size=masked_image.size()[2:], mode='bilinear', align_corners=False)

        # Combine with original image using mask
        result = masked_image * (1 - mask) + output * mask

        return result
