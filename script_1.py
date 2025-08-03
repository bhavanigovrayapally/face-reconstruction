# Create the complete Python implementation files for the face reconstruction project
import os

# Create main project files
project_files = {}

# 1. Requirements.txt
project_files['requirements.txt'] = """torch>=1.8.0
torchvision>=0.9.0
numpy>=1.19.0
opencv-python>=4.5.0
matplotlib>=3.3.0
Pillow>=8.0.0
scikit-image>=0.18.0
tqdm>=4.60.0
tensorboard>=2.5.0
scipy>=1.7.0
lpips>=0.1.4
pytorch-fid>=0.3.0
face-alignment>=1.3.5
dlib>=19.22.0
gdown>=4.0.0
"""

# 2. Config.py
project_files['config.py'] = """import os
from pathlib import Path

class Config:
    # Dataset configuration
    DATASET_NAME = 'celeba'  # celeba, celebahq, ffhq
    DATASET_PATH = 'data/processed/'
    DOWNLOAD_PATH = 'data/raw/'
    
    # Image processing
    IMAGE_SIZE = 256
    MASK_RATIO = 0.3  # Percentage of face to occlude
    MASK_TYPES = ['random_rectangles', 'face_parts', 'irregular']
    
    # Training configuration
    BATCH_SIZE = 16
    NUM_WORKERS = 4
    LEARNING_RATE_G = 0.0002  # Generator learning rate
    LEARNING_RATE_D = 0.0002  # Discriminator learning rate
    BETA1 = 0.5
    BETA2 = 0.999
    NUM_EPOCHS = 100
    
    # Model architecture
    GENERATOR_FEATURES = 64
    DISCRIMINATOR_FEATURES = 64
    USE_ATTENTION = True
    USE_SPECTRAL_NORM = True
    
    # Loss weights
    LAMBDA_ADV = 1.0      # Adversarial loss weight
    LAMBDA_L1 = 100.0     # L1 reconstruction loss weight
    LAMBDA_PERC = 10.0    # Perceptual loss weight
    LAMBDA_STYLE = 250.0  # Style loss weight
    LAMBDA_TV = 0.1       # Total variation loss weight
    
    # Training settings
    CHECKPOINT_INTERVAL = 10
    LOG_INTERVAL = 100
    EVAL_INTERVAL = 1000
    SAVE_IMAGES_INTERVAL = 500
    
    # Paths
    BASE_DIR = Path(__file__).parent
    MODEL_DIR = BASE_DIR / 'models'
    CHECKPOINT_DIR = MODEL_DIR / 'checkpoints'
    PRETRAINED_DIR = MODEL_DIR / 'pretrained'
    RESULTS_DIR = BASE_DIR / 'results'
    LOG_DIR = RESULTS_DIR / 'logs'
    
    # Hardware
    DEVICE = 'cuda'  # 'cuda' or 'cpu'
    MIXED_PRECISION = True
    
    # Create directories
    @classmethod
    def create_dirs(cls):
        dirs = [cls.MODEL_DIR, cls.CHECKPOINT_DIR, cls.PRETRAINED_DIR, 
                cls.RESULTS_DIR, cls.LOG_DIR]
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
"""

# 3. Download data script
project_files['download_data.py'] = """import os
import gdown
import zipfile
import argparse
from pathlib import Path
from config import Config

def download_celeba():
    \"\"\"Download CelebA dataset from Google Drive\"\"\"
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
    \"\"\"Download CelebA-HQ dataset\"\"\"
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
"""

# 4. Main training script
project_files['train.py'] = """import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse
import os
from tqdm import tqdm
import time

from config import Config
from src.data.dataset import FaceDataset
from src.models.generator import Generator
from src.models.discriminator import Discriminator
from src.models.losses import CombinedLoss
from src.utils.utils import save_checkpoint, load_checkpoint
from src.evaluation.metrics import calculate_metrics

class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
        
        # Initialize models
        self.generator = Generator(config).to(self.device)
        self.discriminator = Discriminator(config).to(self.device)
        
        # Initialize optimizers
        self.opt_g = optim.Adam(self.generator.parameters(), 
                               lr=config.LEARNING_RATE_G, 
                               betas=(config.BETA1, config.BETA2))
        self.opt_d = optim.Adam(self.discriminator.parameters(), 
                               lr=config.LEARNING_RATE_D, 
                               betas=(config.BETA1, config.BETA2))
        
        # Initialize loss function
        self.criterion = CombinedLoss(config).to(self.device)
        
        # Initialize data loader
        train_dataset = FaceDataset(config, split='train')
        self.train_loader = DataLoader(train_dataset, 
                                     batch_size=config.BATCH_SIZE,
                                     shuffle=True, 
                                     num_workers=config.NUM_WORKERS,
                                     pin_memory=True)
        
        # Initialize logging
        self.writer = SummaryWriter(config.LOG_DIR)
        self.global_step = 0
        self.epoch = 0
        
        # Mixed precision training
        if config.MIXED_PRECISION:
            self.scaler = torch.cuda.amp.GradScaler()
    
    def train_epoch(self):
        self.generator.train()
        self.discriminator.train()
        
        epoch_losses = {'g_loss': 0, 'd_loss': 0}
        
        for batch_idx, (masked_images, masks, target_images) in enumerate(tqdm(self.train_loader)):
            masked_images = masked_images.to(self.device)
            masks = masks.to(self.device)
            target_images = target_images.to(self.device)
            
            # Train Generator
            self.opt_g.zero_grad()
            
            if self.config.MIXED_PRECISION:
                with torch.cuda.amp.autocast():
                    generated_images = self.generator(masked_images, masks)
                    g_loss = self.criterion.generator_loss(
                        generated_images, target_images, masked_images, masks, self.discriminator)
                
                self.scaler.scale(g_loss).backward()
                self.scaler.step(self.opt_g)
                self.scaler.update()
            else:
                generated_images = self.generator(masked_images, masks)
                g_loss = self.criterion.generator_loss(
                    generated_images, target_images, masked_images, masks, self.discriminator)
                g_loss.backward()
                self.opt_g.step()
            
            # Train Discriminator
            self.opt_d.zero_grad()
            
            if self.config.MIXED_PRECISION:
                with torch.cuda.amp.autocast():
                    d_loss = self.criterion.discriminator_loss(
                        generated_images.detach(), target_images, self.discriminator)
                
                self.scaler.scale(d_loss).backward()
                self.scaler.step(self.opt_d)
                self.scaler.update()
            else:
                d_loss = self.criterion.discriminator_loss(
                    generated_images.detach(), target_images, self.discriminator)
                d_loss.backward()
                self.opt_d.step()
            
            # Accumulate losses
            epoch_losses['g_loss'] += g_loss.item()
            epoch_losses['d_loss'] += d_loss.item()
            
            # Logging
            if batch_idx % self.config.LOG_INTERVAL == 0:
                self.writer.add_scalar('Loss/Generator', g_loss.item(), self.global_step)
                self.writer.add_scalar('Loss/Discriminator', d_loss.item(), self.global_step)
            
            self.global_step += 1
        
        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= len(self.train_loader)
        
        return epoch_losses
    
    def train(self):
        for epoch in range(self.epoch, self.config.NUM_EPOCHS):
            self.epoch = epoch
            start_time = time.time()
            
            # Train one epoch
            losses = self.train_epoch()
            
            # Calculate epoch time
            epoch_time = time.time() - start_time
            
            print(f"Epoch [{epoch+1}/{self.config.NUM_EPOCHS}] "
                  f"G_Loss: {losses['g_loss']:.4f} "
                  f"D_Loss: {losses['d_loss']:.4f} "
                  f"Time: {epoch_time:.2f}s")
            
            # Save checkpoint
            if (epoch + 1) % self.config.CHECKPOINT_INTERVAL == 0:
                checkpoint_path = self.config.CHECKPOINT_DIR / f"epoch_{epoch+1}.pth"
                save_checkpoint({
                    'epoch': epoch + 1,
                    'generator_state_dict': self.generator.state_dict(),
                    'discriminator_state_dict': self.discriminator.state_dict(),
                    'opt_g_state_dict': self.opt_g.state_dict(),
                    'opt_d_state_dict': self.opt_d.state_dict(),
                    'losses': losses
                }, checkpoint_path)
        
        self.writer.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    parser.add_argument('--experiment_name', type=str, default='face_reconstruction',
                       help='Experiment name for logging')
    args = parser.parse_args()
    
    # Initialize config
    config = Config()
    config.create_dirs()
    
    # Update log directory with experiment name
    config.LOG_DIR = config.LOG_DIR / args.experiment_name
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    # Initialize trainer
    trainer = Trainer(config)
    
    # Resume from checkpoint if specified
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        trainer.generator.load_state_dict(checkpoint['generator_state_dict'])
        trainer.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        trainer.opt_g.load_state_dict(checkpoint['opt_g_state_dict'])
        trainer.opt_d.load_state_dict(checkpoint['opt_d_state_dict'])
        trainer.epoch = checkpoint['epoch']
        print(f"Resumed from epoch {trainer.epoch}")
    
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
"""

# Save all files
for filename, content in project_files.items():
    with open(filename, 'w') as f:
        f.write(content)

print("Created main project files:")
for filename in project_files.keys():
    print(f"✓ {filename}")
    
print("\nNext, we'll create the source code modules...")