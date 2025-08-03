import os
import glob
import shutil
from pathlib import Path
import argparse
from sklearn.model_selection import train_test_split

def prepare_dataset(input_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
    """
    Prepare dataset by splitting into train/val/test sets
    """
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
