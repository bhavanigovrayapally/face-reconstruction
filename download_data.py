import os
import gdown
import zipfile
import argparse
from pathlib import Path
from config import Config

def download_celeba():
    """Download CelebA dataset from Google Drive"""
    print("Downloading CelebA dataset...")

    # CelebA images Google Drive link (you'll need to get the actual link)
    # This is a placeholder - replace with actual working links
    celeba_url = "https://drive.google.com/uc?id=0B7EVK8r0v71pZjFTYXZWM3FlRnM"

    download_dir = Path(Config.DOWNLOAD_PATH)
    download_dir.mkdir(parents=True, exist_ok=True)

    zip_path = download_dir / "img_align_celeba.zip"

    try:
        gdown.download(celeba_url, str(zip_path), quiet=False)

        # Extract the dataset
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(download_dir)

        # Clean up
        os.remove(zip_path)
        print("Dataset downloaded and extracted successfully!")

    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Please manually download CelebA from:")
        print("https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html")

def download_celebahq():
    """Download CelebA-HQ dataset"""
    print("CelebA-HQ requires manual download from:")
    print("https://github.com/tkarras/progressive_growing_of_gans")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['celeba', 'celebahq'], 
                       default='celeba', help='Dataset to download')
    args = parser.parse_args()

    if args.dataset == 'celeba':
        download_celeba()
    elif args.dataset == 'celebahq':
        download_celebahq()

if __name__ == "__main__":
    main()
