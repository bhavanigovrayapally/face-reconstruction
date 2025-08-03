import torch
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
