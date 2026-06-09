from torchvision import transforms

# TRAIN TRANSFORMS

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        224,
        scale=(0.75, 1.0)
    ),

    # Random horizontal flip
    transforms.RandomHorizontalFlip(p=0.5),

    # Slight vertical flip augmentation
    transforms.RandomVerticalFlip(p=0.1),

    # Random image rotation
    transforms.RandomRotation(20),

    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.2,
        hue=0.05
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),

    # Randomly erase small image regions
    transforms.RandomErasing(p=0.2),
])



# VALIDATION TRANSFORMS

val_transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.CenterCrop(224),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
