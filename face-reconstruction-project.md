# Face Occlusion Reconstruction Project

## Overview
This project implements a deep learning-based system for reconstructing occluded facial regions using Generative Adversarial Networks (GANs). The system takes partially occluded face images as input and generates realistic completions of the missing facial features.

## Project Architecture

### Directory Structure
```
face_occlusion_reconstruction/
├── data/
│   ├── raw/                    # Original dataset images
│   ├── processed/              # Preprocessed images and masks
│   ├── train/                  # Training split
│   ├── val/                    # Validation split
│   └── test/                   # Test split
├── models/
│   ├── generator/              # GAN generator model
│   ├── discriminator/          # GAN discriminator model
│   ├── pretrained/             # Pre-trained model weights
│   └── checkpoints/            # Training checkpoints
├── src/
│   ├── data/                   # Data loading and preprocessing
│   ├── models/                 # Neural network architectures
│   ├── training/               # Training loops and optimization
│   ├── evaluation/             # Evaluation metrics and testing
│   └── utils/                  # Utility functions
├── notebooks/                  # Jupyter notebooks for exploration
├── results/
│   ├── images/                 # Generated reconstruction results
│   ├── metrics/                # Evaluation scores and logs
│   └── plots/                  # Training curves and visualizations
├── requirements.txt
├── config.py
├── train.py
├── test.py
├── inference.py
├── download_data.py
└── README.md
```

## Technical Specifications

### Model Architecture
- **Generator**: Encoder-Decoder with U-Net architecture
  - Encoder: Feature extraction using ResNet/VGG backbone
  - Decoder: Progressive upsampling with skip connections
  - Attention: Self-attention mechanisms for better feature focusing
  
- **Discriminator**: Dual discriminator approach
  - Global discriminator: Ensures full image coherence
  - Local discriminator: Validates local patch realism

### Loss Functions
1. **Adversarial Loss (GAN)**: Ensures realistic image generation
2. **L1/L2 Reconstruction Loss**: Pixel-level similarity preservation
3. **Perceptual Loss**: VGG feature-based semantic similarity
4. **Style Loss**: Texture and pattern consistency
5. **Total Variation Loss**: Smoothness regularization

### Datasets
- **CelebA**: 200K+ celebrity face images with attributes
- **CelebA-HQ**: High-quality version (1024×1024)
- **FFHQ**: Flickr-Faces-HQ dataset
- **Helen**: Face parsing dataset

### Evaluation Metrics
- **PSNR**: Peak Signal-to-Noise Ratio (pixel-level quality)
- **SSIM**: Structural Similarity Index (perceptual quality)
- **LPIPS**: Learned Perceptual Image Patch Similarity
- **FID**: Fréchet Inception Distance (generation quality)

## Installation and Setup

### Requirements
```bash
Python >= 3.7
PyTorch >= 1.8.0
torchvision >= 0.9.0
numpy >= 1.19.0
opencv-python >= 4.5.0
matplotlib >= 3.3.0
Pillow >= 8.0.0
scikit-image >= 0.18.0
tqdm >= 4.60.0
tensorboard >= 2.5.0
```

### Environment Setup
```bash
# Create virtual environment
python -m venv face_reconstruction_env
source face_reconstruction_env/bin/activate  # On Windows: face_reconstruction_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dataset Download
```bash
# Download and prepare CelebA dataset
python download_data.py --dataset celeba --output_dir data/raw/

# Process and create training splits
python src/data/preprocess.py --input_dir data/raw/ --output_dir data/processed/
```

## Usage Instructions

### 1. Configuration
Edit `config.py` to set your desired parameters:
```python
# Dataset configuration
DATASET_PATH = 'data/processed/'
IMAGE_SIZE = 256
MASK_RATIO = 0.3  # Percentage of face to occlude

# Model configuration
BATCH_SIZE = 16
LEARNING_RATE = 0.0002
NUM_EPOCHS = 100
CHECKPOINT_INTERVAL = 10

# Architecture settings
GENERATOR_FEATURES = 64
DISCRIMINATOR_FEATURES = 64
USE_ATTENTION = True
```

### 2. Training
```bash
# Start training from scratch
python train.py --config config.py --experiment_name face_reconstruction_v1

# Resume training from checkpoint
python train.py --config config.py --resume_from models/checkpoints/epoch_50.pth
```

### 3. Testing and Evaluation
```bash
# Evaluate on test dataset
python test.py --model_path models/checkpoints/best_model.pth --test_dir data/test/

# Generate reconstructions for specific images
python inference.py --model_path models/checkpoints/best_model.pth --input_image path/to/occluded_face.jpg --output_dir results/
```

### 4. Monitoring Training
```bash
# Start TensorBoard
tensorboard --logdir results/logs/
```

## Key Implementation Files

### Core Architecture (src/models/)
- `generator.py`: U-Net based generator with attention
- `discriminator.py`: Dual discriminator architecture
- `losses.py`: Combined loss function implementations
- `networks.py`: Base network components

### Data Pipeline (src/data/)
- `dataset.py`: PyTorch dataset class for face images
- `transforms.py`: Data augmentation and preprocessing
- `masks.py`: Synthetic occlusion mask generation
- `preprocess.py`: Data preparation and splitting

### Training System (src/training/)
- `trainer.py`: Main training loop implementation
- `optimizer.py`: Optimizer and scheduler setup
- `metrics.py`: Training metrics calculation
- `callbacks.py`: Training callbacks and logging

### Evaluation Tools (src/evaluation/)
- `evaluate.py`: Model performance evaluation
- `metrics.py`: PSNR, SSIM, LPIPS, FID calculations
- `visualize.py`: Result visualization tools

## Model Performance

### Expected Results
- **PSNR**: 25-30 dB (higher is better)
- **SSIM**: 0.85-0.95 (higher is better)  
- **LPIPS**: 0.1-0.3 (lower is better)
- **Training Time**: 2-3 days on single GPU (RTX 3080/V100)

### Hardware Requirements
- **Minimum**: GTX 1080 Ti (11GB VRAM)
- **Recommended**: RTX 3080/3090 or V100 (16GB+ VRAM)
- **RAM**: 32GB+ recommended for large datasets
- **Storage**: 100GB+ for datasets and checkpoints

## Advanced Features

### Custom Mask Generation
```python
# Generate various occlusion patterns
python src/data/generate_masks.py --pattern random_rectangles --count 1000
python src/data/generate_masks.py --pattern face_parts --parts eyes,mouth
```

### Multi-GPU Training
```bash
# Distributed training on multiple GPUs
python -m torch.distributed.launch --nproc_per_node=4 train.py --distributed
```

### Transfer Learning
```bash
# Fine-tune on custom dataset
python train.py --pretrained_generator models/pretrained/celeba_generator.pth --dataset custom
```

## Troubleshooting

### Common Issues
1. **Out of Memory**: Reduce batch size in config.py
2. **Slow Training**: Enable mixed precision training with `--amp`
3. **Poor Results**: Increase model capacity or training epochs
4. **Dataset Issues**: Check data preprocessing and mask generation

### Performance Optimization
- Use mixed precision training (`--amp` flag)
- Enable gradient checkpointing for memory efficiency
- Use DataLoader with multiple workers
- Consider model quantization for inference

## Contributing
1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## Citation
If you use this project in your research, please cite:
```bibtex
@misc{face_occlusion_reconstruction,
  title={Face Occlusion Reconstruction using Generative Adversarial Networks},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/face-occlusion-reconstruction}
}
```

## License
MIT License - see LICENSE file for details

## Acknowledgments
- CelebA dataset creators
- PyTorch community
- Original GAN and U-Net papers
- Open source computer vision libraries