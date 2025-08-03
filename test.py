import torch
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
    """Test the trained model and save results"""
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
    print("\nTest Results:")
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
