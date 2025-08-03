# Create a comprehensive project structure and architecture overview
import json

project_structure = {
    "face_occlusion_reconstruction": {
        "directories": {
            "data": {
                "raw": "Original dataset images",
                "processed": "Preprocessed images and masks", 
                "train": "Training split",
                "val": "Validation split",
                "test": "Test split"
            },
            "models": {
                "generator": "GAN generator model",
                "discriminator": "GAN discriminator model",
                "pretrained": "Pre-trained model weights",
                "checkpoints": "Training checkpoints"
            },
            "src": {
                "data": "Data loading and preprocessing",
                "models": "Neural network architectures",
                "training": "Training loops and optimization",
                "evaluation": "Evaluation metrics and testing",
                "utils": "Utility functions"
            },
            "notebooks": "Jupyter notebooks for exploration",
            "results": {
                "images": "Generated reconstruction results",
                "metrics": "Evaluation scores and logs",
                "plots": "Training curves and visualizations"
            }
        },
        "key_files": [
            "requirements.txt",
            "config.py", 
            "train.py",
            "test.py",
            "inference.py",
            "download_data.py",
            "README.md"
        ]
    }
}

# Architecture components overview
architecture_components = {
    "data_pipeline": {
        "datasets": ["CelebA", "CelebA-HQ", "FFHQ", "Helen"],
        "preprocessing": [
            "Face detection and alignment",
            "Mask generation (synthetic occlusions)",
            "Data augmentation",
            "Normalization"
        ]
    },
    "model_architecture": {
        "generator": {
            "type": "Encoder-Decoder with U-Net",
            "encoder": "Feature extraction (ResNet/VGG backbone)",
            "decoder": "Progressive upsampling with skip connections",
            "attention": "Self-attention mechanisms"
        },
        "discriminator": {
            "global": "Full image coherence",
            "local": "Local patch realism"
        }
    },
    "loss_functions": [
        "Adversarial Loss (GAN)",
        "L1/L2 Reconstruction Loss", 
        "Perceptual Loss (VGG features)",
        "Style Loss",
        "Total Variation Loss"
    ],
    "evaluation_metrics": [
        "PSNR (Peak Signal-to-Noise Ratio)",
        "SSIM (Structural Similarity Index)",
        "LPIPS (Learned Perceptual Image Patch Similarity)",
        "FID (Fréchet Inception Distance)"
    ]
}

print("Project Structure:")
print(json.dumps(project_structure, indent=2))
print("\nArchitecture Components:")
print(json.dumps(architecture_components, indent=2))