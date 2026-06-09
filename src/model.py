import torch.nn as nn
from torchvision import models


def create_model(num_classes):

    # Load pretrained EfficientNet-B0 model
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )

    # Freeze initial feature extraction layers
    for param in model.features[:4].parameters():
        param.requires_grad = False

    # Fine-tune deeper layers
    for param in model.features[4:].parameters():
        param.requires_grad = True

    in_features = model.classifier[1].in_features

    # Replace default classifier with custom classification head
    model.classifier = nn.Sequential(

        nn.Dropout(0.4),

        nn.Linear(in_features, 512),

        nn.SiLU(),

        nn.Dropout(0.3),

        nn.Linear(512, num_classes)
    )

    return model

