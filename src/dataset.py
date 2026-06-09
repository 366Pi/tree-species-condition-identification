import json
import pandas as pd
from PIL import Image

from transforms import train_transform, val_transform
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class TreeSpeciesDataset(Dataset):

    def __init__(
        self,
        csv_file,
        mapping_file,
        transform=None
    ):

        # Load CSV file containing image paths and labels
        self.data = pd.read_csv(csv_file)

        # Load class-to-index mapping
        with open(mapping_file, "r") as f:
            mapping = json.load(f)

        self.class_to_idx = mapping["class_to_idx"]

        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        # Get image path and label name
        image_path = self.data.iloc[idx]["image_path"]
        label_name = self.data.iloc[idx]["label"]

        # Open image in RGB format
        image = Image.open(image_path).convert("RGB")

        # Convert label name to numerical label
        label = self.class_to_idx[label_name]

        # Apply transformations if available
        if self.transform:
            image = self.transform(image)

        return image, label

# TRAIN TRANSFORMS


train_transforms = transforms.Compose([

    transforms.Resize((224, 224)),

    # Randomly flip image horizontally
    transforms.RandomHorizontalFlip(p=0.5),

    # Random rotation for augmentation
    transforms.RandomRotation(15),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# VAL / TEST TRANSFORMS


val_transforms = transforms.Compose([

    transforms.RandomResizedCrop(
        size=224,
        scale=(0.8, 1.0)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
