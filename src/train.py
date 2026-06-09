import torch
import torch.nn as nn
import pandas as pd

from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import TreeSpeciesDataset
from transforms import train_transform, val_transform
from model import create_model


# CONFIGURATION

TRAIN_CSV = "data/splits/train.csv"
VAL_CSV = "data/splits/val.csv"

BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = "outputs/checkpoints/best_model.pth"

# DATASETS AND DATALOADERS

train_dataset = TreeSpeciesDataset(
    csv_file=TRAIN_CSV,
    transform=train_transform
)

val_dataset = TreeSpeciesDataset(
    csv_file=VAL_CSV,
    transform=val_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)


# LABEL MAPPING

train_df = pd.read_csv(TRAIN_CSV)

class_names = sorted(
    train_df["label"].unique()
)

label_to_idx = {

    label: idx

    for idx, label in enumerate(class_names)
}

NUM_CLASSES = len(class_names)


# MODEL SETUP

model = create_model(NUM_CLASSES)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)

# TRAINING FUNCTION

def train_one_epoch():

    model.train()

    running_loss = 0

    correct = 0

    total = 0

    loop = tqdm(train_loader)

    for images, labels in loop:

        # Convert label names into numerical indices
        labels = [
            label_to_idx[label]
            for label in labels
        ]

        labels = torch.tensor(labels)

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)

        correct += predicted.eq(labels).sum().item()

        acc = 100 * correct / total

        loop.set_description(
            f"Train Loss: {loss.item():.4f} | "
            f"Acc: {acc:.2f}%"
        )

    return running_loss / len(train_loader)


# VALIDATION FUNCTION

def validate():

    model.eval()

    running_loss = 0

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            labels = [
                label_to_idx[label]
                for label in labels
            ]

            labels = torch.tensor(labels)

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = outputs.max(1)

            total += labels.size(0)

            correct += predicted.eq(labels).sum().item()

    acc = 100 * correct / total

    return running_loss / len(val_loader), acc


# TRAINING LOOP

best_acc = 0

for epoch in range(EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    train_loss = train_one_epoch()

    val_loss, val_acc = validate()

    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.2f}%"
    )

    # Save model if validation accuracy improves
    if val_acc > best_acc:

        best_acc = val_acc

        torch.save(
            model.state_dict(),
            CHECKPOINT_PATH
        )

        print(
            f"Best model saved "
            f"with accuracy {best_acc:.2f}%"
        )

print("\nTraining Complete.")

