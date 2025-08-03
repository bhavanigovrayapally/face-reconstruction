import torch
from torch.utils.data import Dataset
import os
from PIL import Image
import numpy as np
import cv2
from torchvision import transforms
import random

class FaceDataset(Dataset):
    def __init__(self, config, split='train'):
        self.config = config
        self.split = split
        self.image_size = config.IMAGE_SIZE

        # Get image paths
        data_dir = os.path.join(config.DATASET_PATH, split)
        self.image_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            self.image_paths.extend(glob.glob(os.path.join(data_dir, ext)))

        # Transforms
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def generate_mask(self, height, width):
        """Generate random occlusion mask"""
        mask = np.zeros((height, width), dtype=np.uint8)

        mask_type = random.choice(self.config.MASK_TYPES)

        if mask_type == 'random_rectangles':
            # Random rectangular occlusions
            num_rects = random.randint(1, 3)
            for _ in range(num_rects):
                x1 = random.randint(0, width // 2)
                y1 = random.randint(0, height // 2)
                x2 = random.randint(x1 + 20, min(x1 + width // 3, width))
                y2 = random.randint(y1 + 20, min(y1 + height // 3, height))
                mask[y1:y2, x1:x2] = 1

        elif mask_type == 'face_parts':
            # Occlude specific face parts (eyes, mouth, etc.)
            # This is a simplified version - in practice, you'd use face landmarks

            # Eyes region
            if random.random() < 0.5:
                mask[height//4:height//2, width//4:3*width//4] = 1

            # Mouth region  
            if random.random() < 0.5:
                mask[2*height//3:5*height//6, width//3:2*width//3] = 1

        elif mask_type == 'irregular':
            # Generate irregular shaped masks
            mask = self.generate_irregular_mask(height, width)

        return mask

    def generate_irregular_mask(self, height, width):
        """Generate irregular shaped mask using random walks"""
        mask = np.zeros((height, width), dtype=np.uint8)

        # Number of random walks
        num_walks = random.randint(1, 4)

        for _ in range(num_walks):
            # Random starting point
            start_x = random.randint(0, width - 1)
            start_y = random.randint(0, height - 1)

            # Random walk parameters
            walk_length = random.randint(20, 100)
            line_width = random.randint(5, 20)

            points = [(start_x, start_y)]

            for _ in range(walk_length):
                last_x, last_y = points[-1]

                # Random direction
                dx = random.randint(-10, 10)
                dy = random.randint(-10, 10)

                new_x = np.clip(last_x + dx, 0, width - 1)
                new_y = np.clip(last_y + dy, 0, height - 1)

                points.append((new_x, new_y))

            # Draw the walk on mask
            for i in range(len(points) - 1):
                cv2.line(mask, points[i], points[i + 1], 1, line_width)

        return mask

    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')

        # Apply transforms
        image = self.transform(image)

        # Generate mask
        mask = self.generate_mask(self.image_size, self.image_size)
        mask = torch.from_numpy(mask).float().unsqueeze(0)  # Add channel dimension

        # Create masked image
        masked_image = image * (1 - mask)

        return masked_image, mask, image
