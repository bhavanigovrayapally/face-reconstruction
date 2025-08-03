import torch
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def save_checkpoint(state, filename):
    """Save model checkpoint"""
    torch.save(state, filename)
    print(f"Checkpoint saved: {filename}")

def load_checkpoint(filename):
    """Load model checkpoint"""
    if os.path.isfile(filename):
        print(f"Loading checkpoint: {filename}")
        return torch.load(filename)
    else:
        print(f"No checkpoint found at: {filename}")
        return None

def denormalize(tensor):
    """Denormalize tensor from [-1, 1] to [0, 1]"""
    return (tensor + 1) / 2

def tensor_to_image(tensor):
    """Convert tensor to PIL Image"""
    tensor = denormalize(tensor)
    tensor = torch.clamp(tensor, 0, 1)

    if tensor.dim() == 4:  # Batch dimension
        tensor = tensor[0]

    if tensor.dim() == 3:  # Channel dimension
        tensor = tensor.permute(1, 2, 0)

    numpy_image = tensor.cpu().numpy()
    return Image.fromarray((numpy_image * 255).astype(np.uint8))

def save_image_grid(images, filepath, nrow=4):
    """Save a grid of images"""
    from torchvision.utils import make_grid

    grid = make_grid(images, nrow=nrow, normalize=True, range=(-1, 1))
    grid_np = grid.permute(1, 2, 0).cpu().numpy()

    plt.figure(figsize=(12, 12))
    plt.imshow(grid_np)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

def count_parameters(model):
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def initialize_weights(model):
    """Initialize model weights"""
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            torch.nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.BatchNorm2d):
            torch.nn.init.normal_(m.weight, 1.0, 0.02)
            torch.nn.init.constant_(m.bias, 0)
