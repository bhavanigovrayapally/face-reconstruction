import torch
import argparse
import os
from PIL import Image
import numpy as np
from torchvision import transforms

from config import Config
from src.models.generator import Generator
from src.utils.utils import load_checkpoint, tensor_to_image

def preprocess_image(image_path, image_size):
    """Preprocess input image"""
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
    """Create mask from image file"""
    mask = Image.open(mask_path).convert('L')  # Convert to grayscale

    # Resize mask
    mask = mask.resize((image_size, image_size))

    # Convert to tensor
    mask_array = np.array(mask) / 255.0  # Normalize to [0, 1]
    mask_tensor = torch.from_numpy(mask_array).float().unsqueeze(0).unsqueeze(0)

    return mask_tensor

def inference(config, model_path, input_image_path, mask_path, output_dir):
    """Run inference on a single image"""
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
