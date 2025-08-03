import os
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
