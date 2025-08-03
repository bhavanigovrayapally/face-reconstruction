# Create the source code modules directory structure and core model files
import os

# Create directory structure
directories = [
    'src',
    'src/data', 
    'src/models',
    'src/training',
    'src/evaluation',
    'src/utils'
]

for dir_path in directories:
    os.makedirs(dir_path, exist_ok=True)
    # Create __init__.py files
    with open(f"{dir_path}/__init__.py", 'w') as f:
        f.write("# Package initialization\n")

# Create core model files
model_files = {}

# 1. Generator model (U-Net with attention)
model_files['src/models/generator.py'] = """import torch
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
"""

# 2. Discriminator model
model_files['src/models/discriminator.py'] = """import torch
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
"""

# 3. Combined loss function
model_files['src/models/losses.py'] = """import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg16(pretrained=True).features
        self.feature_extractor = nn.Sequential(*list(vgg.children())[:16])  # Up to relu3_3
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.feature_extractor.eval()
    
    def forward(self, pred, target):
        pred_features = self.feature_extractor(pred)
        target_features = self.feature_extractor(target)
        return F.mse_loss(pred_features, target_features)

class StyleLoss(nn.Module):
    def __init__(self):
        super(StyleLoss, self).__init__()
        vgg = models.vgg16(pretrained=True).features
        self.feature_extractor = nn.Sequential(*list(vgg.children())[:16])
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.feature_extractor.eval()
    
    def gram_matrix(self, x):
        batch_size, channels, height, width = x.size()
        features = x.view(batch_size, channels, height * width)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (channels * height * width)
    
    def forward(self, pred, target):
        pred_features = self.feature_extractor(pred)
        target_features = self.feature_extractor(target)
        
        pred_gram = self.gram_matrix(pred_features)
        target_gram = self.gram_matrix(target_features)
        
        return F.mse_loss(pred_gram, target_gram)

class TotalVariationLoss(nn.Module):
    def __init__(self):
        super(TotalVariationLoss, self).__init__()
    
    def forward(self, x):
        batch_size, channels, height, width = x.size()
        tv_h = torch.pow(x[:, :, 1:, :] - x[:, :, :-1, :], 2).sum()
        tv_w = torch.pow(x[:, :, :, 1:] - x[:, :, :, :-1], 2).sum()
        return (tv_h + tv_w) / (batch_size * channels * height * width)

class CombinedLoss(nn.Module):
    def __init__(self, config):
        super(CombinedLoss, self).__init__()
        self.config = config
        
        # Loss components
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.perceptual_loss = PerceptualLoss()
        self.style_loss = StyleLoss()
        self.tv_loss = TotalVariationLoss()
        
    def adversarial_loss_g(self, fake_global, fake_local):
        # Generator wants discriminator to classify fake as real
        loss_global = self.bce_loss(fake_global, torch.ones_like(fake_global))
        loss_local = self.bce_loss(fake_local, torch.ones_like(fake_local))
        return loss_global + loss_local
    
    def adversarial_loss_d(self, real_global, real_local, fake_global, fake_local):
        # Discriminator wants to classify real as real and fake as fake
        loss_real_global = self.bce_loss(real_global, torch.ones_like(real_global))
        loss_real_local = self.bce_loss(real_local, torch.ones_like(real_local))
        loss_fake_global = self.bce_loss(fake_global, torch.zeros_like(fake_global))
        loss_fake_local = self.bce_loss(fake_local, torch.zeros_like(fake_local))
        
        return (loss_real_global + loss_real_local + loss_fake_global + loss_fake_local) * 0.5
    
    def generator_loss(self, generated, target, masked_input, mask, discriminator):
        # Adversarial loss
        fake_global, fake_local = discriminator(generated)
        adv_loss = self.adversarial_loss_g(fake_global, fake_local)
        
        # Reconstruction loss (only on masked regions)
        recon_loss = self.l1_loss(generated * mask, target * mask)
        
        # Perceptual loss
        perc_loss = self.perceptual_loss(generated, target)
        
        # Style loss
        style_loss = self.style_loss(generated, target)
        
        # Total variation loss
        tv_loss = self.tv_loss(generated * mask)
        
        # Combine losses
        total_loss = (self.config.LAMBDA_ADV * adv_loss +
                     self.config.LAMBDA_L1 * recon_loss +
                     self.config.LAMBDA_PERC * perc_loss +
                     self.config.LAMBDA_STYLE * style_loss +
                     self.config.LAMBDA_TV * tv_loss)
        
        return total_loss
    
    def discriminator_loss(self, generated, target, discriminator):
        # Real images
        real_global, real_local = discriminator(target)
        
        # Fake images
        fake_global, fake_local = discriminator(generated)
        
        # Adversarial loss
        d_loss = self.adversarial_loss_d(real_global, real_local, fake_global, fake_local)
        
        return d_loss
"""

# 4. Dataset class
model_files['src/data/dataset.py'] = """import torch
from torch.utils.data import Dataset
import os
from PIL import Image
import numpy as np
import cv2
from torchvision import transforms
import random

class FaceDataset(Dataset):
    def __init__(self, config, split='train'):
        self.config = config
        self.split = split
        self.image_size = config.IMAGE_SIZE
        
        # Get image paths
        data_dir = os.path.join(config.DATASET_PATH, split)
        self.image_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            self.image_paths.extend(glob.glob(os.path.join(data_dir, ext)))
        
        # Transforms
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.mask_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor()
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def generate_mask(self, height, width):
        \"\"\"Generate random occlusion mask\"\"\"
        mask = np.zeros((height, width), dtype=np.uint8)
        
        mask_type = random.choice(self.config.MASK_TYPES)
        
        if mask_type == 'random_rectangles':
            # Random rectangular occlusions
            num_rects = random.randint(1, 3)
            for _ in range(num_rects):
                x1 = random.randint(0, width // 2)
                y1 = random.randint(0, height // 2)
                x2 = random.randint(x1 + 20, min(x1 + width // 3, width))
                y2 = random.randint(y1 + 20, min(y1 + height // 3, height))
                mask[y1:y2, x1:x2] = 1
                
        elif mask_type == 'face_parts':
            # Occlude specific face parts (eyes, mouth, etc.)
            # This is a simplified version - in practice, you'd use face landmarks
            
            # Eyes region
            if random.random() < 0.5:
                mask[height//4:height//2, width//4:3*width//4] = 1
            
            # Mouth region  
            if random.random() < 0.5:
                mask[2*height//3:5*height//6, width//3:2*width//3] = 1
                
        elif mask_type == 'irregular':
            # Generate irregular shaped masks
            mask = self.generate_irregular_mask(height, width)
        
        return mask
    
    def generate_irregular_mask(self, height, width):
        \"\"\"Generate irregular shaped mask using random walks\"\"\"
        mask = np.zeros((height, width), dtype=np.uint8)
        
        # Number of random walks
        num_walks = random.randint(1, 4)
        
        for _ in range(num_walks):
            # Random starting point
            start_x = random.randint(0, width - 1)
            start_y = random.randint(0, height - 1)
            
            # Random walk parameters
            walk_length = random.randint(20, 100)
            line_width = random.randint(5, 20)
            
            points = [(start_x, start_y)]
            
            for _ in range(walk_length):
                last_x, last_y = points[-1]
                
                # Random direction
                dx = random.randint(-10, 10)
                dy = random.randint(-10, 10)
                
                new_x = np.clip(last_x + dx, 0, width - 1)
                new_y = np.clip(last_y + dy, 0, height - 1)
                
                points.append((new_x, new_y))
            
            # Draw the walk on mask
            for i in range(len(points) - 1):
                cv2.line(mask, points[i], points[i + 1], 1, line_width)
        
        return mask
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        
        # Apply transforms
        image = self.transform(image)
        
        # Generate mask
        mask = self.generate_mask(self.image_size, self.image_size)
        mask = torch.from_numpy(mask).float().unsqueeze(0)  # Add channel dimension
        
        # Create masked image
        masked_image = image * (1 - mask)
        
        return masked_image, mask, image
"""

# Save all model files
for filepath, content in model_files.items():
    with open(filepath, 'w') as f:
        f.write(content)

print("Created core model files:")
for filepath in model_files.keys():
    print(f"✓ {filepath}")

print(f"\nCreated {len(directories)} directories with __init__.py files")
print("Core model architecture is now complete!")