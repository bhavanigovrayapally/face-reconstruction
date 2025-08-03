# Create remaining utility files and evaluation modules
import os

utility_files = {}

# 1. Utility functions
utility_files['src/utils/utils.py'] = """import torch
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def save_checkpoint(state, filename):
    \"\"\"Save model checkpoint\"\"\"
    torch.save(state, filename)
    print(f"Checkpoint saved: {filename}")

def load_checkpoint(filename):
    \"\"\"Load model checkpoint\"\"\"
    if os.path.isfile(filename):
        print(f"Loading checkpoint: {filename}")
        return torch.load(filename)
    else:
        print(f"No checkpoint found at: {filename}")
        return None

def denormalize(tensor):
    \"\"\"Denormalize tensor from [-1, 1] to [0, 1]\"\"\"
    return (tensor + 1) / 2

def tensor_to_image(tensor):
    \"\"\"Convert tensor to PIL Image\"\"\"
    tensor = denormalize(tensor)
    tensor = torch.clamp(tensor, 0, 1)
    
    if tensor.dim() == 4:  # Batch dimension
        tensor = tensor[0]
    
    if tensor.dim() == 3:  # Channel dimension
        tensor = tensor.permute(1, 2, 0)
    
    numpy_image = tensor.cpu().numpy()
    return Image.fromarray((numpy_image * 255).astype(np.uint8))

def save_image_grid(images, filepath, nrow=4):
    \"\"\"Save a grid of images\"\"\"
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
    \"\"\"Count trainable parameters in model\"\"\"
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def initialize_weights(model):
    \"\"\"Initialize model weights\"\"\"
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            torch.nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.BatchNorm2d):
            torch.nn.init.normal_(m.weight, 1.0, 0.02)
            torch.nn.init.constant_(m.bias, 0)
"""

# 2. Evaluation metrics
utility_files['src/evaluation/metrics.py'] = """import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips

class EvaluationMetrics:
    def __init__(self, device='cuda'):
        self.device = device
        # Initialize LPIPS network
        self.lpips_fn = lpips.LPIPS(net='alex').to(device)
    
    def calculate_psnr(self, img1, img2, mask=None):
        \"\"\"Calculate PSNR between two images\"\"\"
        # Convert to numpy and denormalize
        img1_np = self._tensor_to_numpy(img1)
        img2_np = self._tensor_to_numpy(img2)
        
        if mask is not None:
            mask_np = mask.cpu().numpy().squeeze()
            # Only calculate PSNR on masked regions
            img1_masked = img1_np * mask_np
            img2_masked = img2_np * mask_np
            return psnr(img1_masked, img2_masked, data_range=1.0)
        else:
            return psnr(img1_np, img2_np, data_range=1.0)
    
    def calculate_ssim(self, img1, img2, mask=None):
        \"\"\"Calculate SSIM between two images\"\"\"
        img1_np = self._tensor_to_numpy(img1)
        img2_np = self._tensor_to_numpy(img2)
        
        if mask is not None:
            mask_np = mask.cpu().numpy().squeeze()
            # Only calculate SSIM on masked regions
            img1_masked = img1_np * mask_np
            img2_masked = img2_np * mask_np
            return ssim(img1_masked, img2_masked, multichannel=True, data_range=1.0)
        else:
            return ssim(img1_np, img2_np, multichannel=True, data_range=1.0)
    
    def calculate_lpips(self, img1, img2):
        \"\"\"Calculate LPIPS between two images\"\"\"
        # LPIPS expects tensors in [-1, 1] range
        with torch.no_grad():
            lpips_score = self.lpips_fn(img1, img2)
        return lpips_score.item()
    
    def calculate_l1_loss(self, img1, img2, mask=None):
        \"\"\"Calculate L1 loss\"\"\"
        if mask is not None:
            loss = F.l1_loss(img1 * mask, img2 * mask)
        else:
            loss = F.l1_loss(img1, img2)
        return loss.item()
    
    def calculate_l2_loss(self, img1, img2, mask=None):
        \"\"\"Calculate L2 loss\"\"\"
        if mask is not None:
            loss = F.mse_loss(img1 * mask, img2 * mask)
        else:
            loss = F.mse_loss(img1, img2)
        return loss.item()
    
    def _tensor_to_numpy(self, tensor):
        \"\"\"Convert tensor to numpy array\"\"\"
        # Denormalize from [-1, 1] to [0, 1]
        tensor = (tensor + 1) / 2
        tensor = torch.clamp(tensor, 0, 1)
        
        if tensor.dim() == 4:  # Remove batch dimension
            tensor = tensor[0]
        
        # Convert to numpy and transpose to HWC format
        numpy_array = tensor.permute(1, 2, 0).cpu().numpy()
        return numpy_array
    
    def evaluate_batch(self, generated, target, masks):
        \"\"\"Evaluate a batch of images\"\"\"
        batch_size = generated.size(0)
        
        metrics = {
            'psnr': [],
            'ssim': [],
            'lpips': [],
            'l1': [],
            'l2': []
        }
        
        for i in range(batch_size):
            gen_img = generated[i:i+1]
            target_img = target[i:i+1]
            mask = masks[i:i+1]
            
            # Calculate metrics
            metrics['psnr'].append(self.calculate_psnr(target_img, gen_img, mask))
            metrics['ssim'].append(self.calculate_ssim(target_img, gen_img, mask))
            metrics['lpips'].append(self.calculate_lpips(gen_img, target_img))
            metrics['l1'].append(self.calculate_l1_loss(gen_img, target_img, mask))
            metrics['l2'].append(self.calculate_l2_loss(gen_img, target_img, mask))
        
        # Average metrics
        for key in metrics:
            metrics[key] = np.mean(metrics[key])
        
        return metrics

def calculate_metrics(generated, target, masks, device='cuda'):
    \"\"\"Convenience function to calculate all metrics\"\"\"
    evaluator = EvaluationMetrics(device)
    return evaluator.evaluate_batch(generated, target, masks)
"""

# 3. Test script
utility_files['test.py'] = """import torch
import argparse
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

from config import Config
from src.data.dataset import FaceDataset
from src.models.generator import Generator
from src.evaluation.metrics import EvaluationMetrics
from src.utils.utils import load_checkpoint, save_image_grid, tensor_to_image

def test_model(config, model_path, output_dir):
    \"\"\"Test the trained model and save results\"\"\"
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    
    # Load model
    generator = Generator(config).to(device)
    checkpoint = load_checkpoint(model_path)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.eval()
    
    # Load test dataset
    test_dataset = FaceDataset(config, split='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    
    # Initialize metrics
    evaluator = EvaluationMetrics(device)
    
    all_metrics = {
        'psnr': [],
        'ssim': [],
        'lpips': [],
        'l1': [],
        'l2': []
    }
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'results'), exist_ok=True)
    
    print("Testing model...")
    with torch.no_grad():
        for i, (masked_images, masks, target_images) in enumerate(tqdm(test_loader)):
            masked_images = masked_images.to(device)
            masks = masks.to(device)
            target_images = target_images.to(device)
            
            # Generate reconstructed image
            generated_images = generator(masked_images, masks)
            
            # Calculate metrics
            metrics = evaluator.evaluate_batch(generated_images, target_images, masks)
            
            # Accumulate metrics
            for key in all_metrics:
                all_metrics[key].append(metrics[key])
            
            # Save sample results
            if i < 50:  # Save first 50 results
                # Create comparison image
                comparison = torch.cat([
                    masked_images, 
                    generated_images, 
                    target_images
                ], dim=3)  # Concatenate horizontally
                
                result_path = os.path.join(output_dir, 'results', f'result_{i:04d}.png')
                save_image_grid(comparison, result_path, nrow=1)
    
    # Calculate average metrics
    avg_metrics = {}
    for key in all_metrics:
        avg_metrics[key] = sum(all_metrics[key]) / len(all_metrics[key])
    
    # Print results
    print("\\nTest Results:")
    print(f"PSNR: {avg_metrics['psnr']:.4f}")
    print(f"SSIM: {avg_metrics['ssim']:.4f}")
    print(f"LPIPS: {avg_metrics['lpips']:.4f}")
    print(f"L1 Loss: {avg_metrics['l1']:.4f}")
    print(f"L2 Loss: {avg_metrics['l2']:.4f}")
    
    # Save metrics to file
    metrics_path = os.path.join(output_dir, 'test_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(avg_metrics, f, indent=4)
    
    return avg_metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--output_dir', type=str, default='results/test',
                       help='Output directory for test results')
    args = parser.parse_args()
    
    # Initialize config
    config = Config()
    
    # Test model
    test_model(config, args.model_path, args.output_dir)

if __name__ == "__main__":
    main()
"""

# 4. Inference script
utility_files['inference.py'] = """import torch
import argparse
import os
from PIL import Image
import numpy as np
from torchvision import transforms

from config import Config
from src.models.generator import Generator
from src.utils.utils import load_checkpoint, tensor_to_image

def preprocess_image(image_path, image_size):
    \"\"\"Preprocess input image\"\"\"
    # Load image
    image = Image.open(image_path).convert('RGB')
    
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return image_tensor

def create_mask_from_image(mask_path, image_size):
    \"\"\"Create mask from image file\"\"\"
    mask = Image.open(mask_path).convert('L')  # Convert to grayscale
    
    # Resize mask
    mask = mask.resize((image_size, image_size))
    
    # Convert to tensor
    mask_array = np.array(mask) / 255.0  # Normalize to [0, 1]
    mask_tensor = torch.from_numpy(mask_array).float().unsqueeze(0).unsqueeze(0)
    
    return mask_tensor

def inference(config, model_path, input_image_path, mask_path, output_dir):
    \"\"\"Run inference on a single image\"\"\"
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    
    # Load model
    generator = Generator(config).to(device)
    checkpoint = load_checkpoint(model_path)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.eval()
    
    # Preprocess input
    original_image = preprocess_image(input_image_path, config.IMAGE_SIZE).to(device)
    mask = create_mask_from_image(mask_path, config.IMAGE_SIZE).to(device)
    
    # Create masked image
    masked_image = original_image * (1 - mask)
    
    # Generate reconstruction
    with torch.no_grad():
        reconstructed_image = generator(masked_image, mask)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save results
    original_pil = tensor_to_image(original_image)
    masked_pil = tensor_to_image(masked_image)
    reconstructed_pil = tensor_to_image(reconstructed_image)
    mask_pil = tensor_to_image(mask.repeat(1, 3, 1, 1))  # Convert to 3-channel for visualization
    
    original_pil.save(os.path.join(output_dir, 'original.png'))
    masked_pil.save(os.path.join(output_dir, 'masked.png'))
    reconstructed_pil.save(os.path.join(output_dir, 'reconstructed.png'))
    mask_pil.save(os.path.join(output_dir, 'mask.png'))
    
    # Create comparison
    width, height = original_pil.size
    comparison = Image.new('RGB', (width * 4, height))
    comparison.paste(original_pil, (0, 0))
    comparison.paste(masked_pil, (width, 0))
    comparison.paste(reconstructed_pil, (width * 2, 0))
    comparison.paste(mask_pil, (width * 3, 0))
    comparison.save(os.path.join(output_dir, 'comparison.png'))
    
    print(f"Results saved to: {output_dir}")
    return reconstructed_pil

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--input_image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--mask_image', type=str, required=True,
                       help='Path to mask image (white = occluded)')
    parser.add_argument('--output_dir', type=str, default='results/inference',
                       help='Output directory for results')
    args = parser.parse_args()
    
    # Initialize config
    config = Config()
    
    # Run inference
    inference(config, args.model_path, args.input_image, args.mask_image, args.output_dir)

if __name__ == "__main__":
    main()
"""

# 5. Data preprocessing script
utility_files['src/data/preprocess.py'] = """import os
import glob
import shutil
from pathlib import Path
import argparse
from sklearn.model_selection import train_test_split

def prepare_dataset(input_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
    \"\"\"
    Prepare dataset by splitting into train/val/test sets
    \"\"\"
    # Create output directories
    splits = ['train', 'val', 'test']
    for split in splits:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    
    # Get all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    all_images = []
    
    for ext in image_extensions:
        all_images.extend(glob.glob(os.path.join(input_dir, '**', ext), recursive=True))
    
    print(f"Found {len(all_images)} images")
    
    # Split dataset
    test_ratio = 1 - train_ratio - val_ratio
    
    # First split: train+val vs test
    train_val, test = train_test_split(all_images, test_size=test_ratio, random_state=42)
    
    # Second split: train vs val
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(train_val, test_size=val_ratio_adjusted, random_state=42)
    
    # Copy files to respective directories
    datasets = {
        'train': train,
        'val': val,
        'test': test
    }
    
    for split, image_list in datasets.items():
        print(f"Copying {len(image_list)} images to {split} set...")
        
        for i, src_path in enumerate(image_list):
            # Generate new filename
            ext = os.path.splitext(src_path)[1]
            dst_filename = f"{i:06d}{ext}"
            dst_path = os.path.join(output_dir, split, dst_filename)
            
            # Copy file
            shutil.copy2(src_path, dst_path)
    
    print("Dataset preparation complete!")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Input directory containing raw images')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for processed dataset')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Ratio of training data')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                       help='Ratio of validation data')
    args = parser.parse_args()
    
    prepare_dataset(args.input_dir, args.output_dir, args.train_ratio, args.val_ratio)

if __name__ == "__main__":
    main()
"""

# Save all utility files
for filepath, content in utility_files.items():
    with open(filepath, 'w') as f:
        f.write(content)

print("Created utility and evaluation files:")
for filepath in utility_files.keys():
    print(f"✓ {filepath}")

print("\nProject structure is now complete! 🎉")
print("All core components have been created:")
print("- Model architectures (Generator, Discriminator)")
print("- Loss functions (Combined GAN losses)")
print("- Data pipeline (Dataset class with mask generation)")
print("- Training script")
print("- Testing and inference scripts") 
print("- Evaluation metrics (PSNR, SSIM, LPIPS)")
print("- Utility functions")