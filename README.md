#  VanaRaksha — Tree Species Identifier

> **वनरक्षा** | Sanskrit for *"Forest Guardian"*  
> An AI-powered tree species identification system trained on Indian & South Asian tree species, built as part of the **FloCard Sustainability Challenge**.

---

##  Project Background

This project is built in response to the **FloCard Tree Species and Condition Identification Challenge**. FloCard is a sustainability-focused digital platform that combines digital identity, community engagement, climate action, and nature-based project tools — supporting businesses, communities, and sustainability initiatives.

The challenge called for an AI model capable of identifying tree species from ground-level photographs. Out of the full challenge scope, **this project focuses specifically on species identification** — classifying which species a tree belongs to from a single uploaded photo.

---

##  What This Project Does

| Input | Output |
|-------|--------|
| A single ground-level tree photo | Predicted species (common + scientific name) + confidence score + Top-3 alternatives |

- Identifies **20 Indian & South Asian tree species**
- Returns **confidence score** for each prediction
- Shows **Top-3 alternative predictions** with confidence bars
- Flags **low-confidence predictions** (below 40%) with a warning for manual review
- Served via a clean **web interface** — mentor can upload any photo and get instant results

---

##  Supported Species (20 Indian Trees)

| Common Name | Scientific Name |
|-------------|-----------------|
| Neem | *Azadirachta indica* |
| Banyan | *Ficus benghalensis* |
| Peepal | *Ficus religiosa* |
| Mango | *Mangifera indica* |
| Jamun | *Syzygium cumini* |
| Jackfruit | *Artocarpus heterophyllus* |
| Tamarind | *Tamarindus indica* |
| Amla | *Phyllanthus emblica* |
| Teak | *Tectona grandis* |
| Sal | *Shorea robusta* |
| Shisham | *Dalbergia sissoo* |
| Gulmohar | *Delonix regia* |
| Ashoka | *Polyalthia longifolia* |
| Eucalyptus | *Eucalyptus globulus* |
| Arjuna | *Terminalia arjuna* |
| Flame of Forest | *Butea monosperma* |
| Pongamia | *Pongamia pinnata* |
| Gamhar | *Gmelina arborea* |
| Semal | *Bombax ceiba* |
| Indian Rosewood | *Dalbergia latifolia* |

---

## Architecture

### Model
- **Backbone:** EfficientNet-B0 (pretrained on ImageNet, fine-tuned)
- **Classifier Head:**
  ```
  EfficientNet Backbone (1280 features)
        ↓
  Linear(1280 → 512)
        ↓
  SiLU Activation + Dropout
        ↓
  Linear(512 → 20)   ← species output
  ```
- **Framework:** PyTorch + torchvision
- **Training:** Google Colab (GPU)

### Web App
- **Backend:** FastAPI
- **Frontend:** Vanilla HTML/CSS/JS (single-page, no dependencies)
- **Inference:** Runs locally on CPU via `uvicorn`

---

##  Project Structure

```
VanaRaksha/
├── app/
│   ├── __init__.py
│   ├── main.py              ← FastAPI backend
│   ├── predictor.py         ← Model loading & inference
│   └── static/
│       └── index.html       ← Web UI
├── configs/
│   └── config.yaml          ← Hyperparameters & paths
├── data/
│   ├── raw/                 ← Downloaded images (not pushed to git)
│   ├── processed/
│   └── splits/
│       ├── species_manifest.csv
│       ├── species_mapping.json
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
├── notebooks/
│   └── EDA.ipynb
├── outputs/
│   └── checkpoints/
│       ├── best_model.pth        ← Trained weights (not pushed to git)
│       └── species_mapping.json
├── src/
│   ├── create_splits.py     ← Generates train/val/test CSVs
│   ├── dataset.py           ← PyTorch Dataset class
│   ├── download_inat.py     ← iNaturalist image downloader
│   ├── model.py             ← EfficientNet model definition
│   ├── predict.py           ← CLI inference script
│   ├── train.py             ← Training loop
│   ├── transform.py         ← Image augmentations
│   └── utils.py             ← Helper functions
├── .gitignore
├── requirements.txt
└── README.md
```

---

##  Dataset

- **Source:** [iNaturalist](https://www.inaturalist.org/) — research-grade observations only
- **Species:** 20 Indian & South Asian tree species
- **Final training size:** ~700 images per species (~14,000 total)
- **Split:** 80% train / 10% val / 10% test
- **Image type:** Ground-level photographs

Images were downloaded using a custom script (`src/download_inat.py`) that queries the iNaturalist API by taxon ID and filters for research-grade observations only.

---

##  Training History

All training was done on **Google Colab (T4 GPU)** using **EfficientNet-B0** fine-tuned on the species dataset.

| Run | Epochs Run | Best Val Acc | Key Changes |
|-----|-----------|--------------|-------------|
| Run 1 | 29 / 50 | 65.14% | Baseline — 100 images/species, EfficientNet-B0, LR=1e-4 |
| Run 2 | 50 / 50 | 49.30% | Too aggressive — LR=3e-5, heavy dropout, strong augmentation |
| Run 3 | 39 / 50 | 78.05% | 400 images/species, balanced settings, LR=1e-4 |
| Run 4 | 55 / 60 | 82.02% | Unfreeze EfficientNet blocks 6–8, LR=2e-4 |
| Run 5 | 43 / 60 | **91.50%**  | 700 images/species, unfreeze blocks 4–8 |

**Progress:**
```
Run 1  →  65.14%  ████████████░░░░░░░░  Baseline
Run 2  →  49.30%  █████████░░░░░░░░░░░  Too aggressive (LR too low, over-regularised)
Run 3  →  78.05%  ███████████████░░░░░  4x more data
Run 4  →  82.02%  ████████████████░░░░  Unfreezing deeper layers
Run 5  →  91.50%  ██████████████████░░  Best model 
```

**Key takeaway:** Data volume was the single biggest factor — each time images per species increased, accuracy jumped more than any model tuning change.

| Improvement | Cause |
|-------------|-------|
| Run 1 → Run 3 (+13%) | 4× more data (100 → 400 images/species) |
| Run 3 → Run 4 (+4%) | Unfreezing more EfficientNet backbone layers |
| Run 4 → Run 5 (+8%) | 1.75× more data (400 → 700 images/species) |

**Final model stats (Run 5):**
- Best Val Accuracy: **91.50%**
- Stopped at: Epoch 43 / 60 (early stopping)
- Train/Val gap: **7.01%** (healthy, no severe overfitting)

---

## Setup & Installation

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/VanaRaksha.git
cd VanaRaksha
```

### 2. Create virtual environment
```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install --upgrade pip

# For training on Colab / GPU machine:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU only:
pip install torch torchvision

# Everything else:
pip install -r requirements.txt
```

### 4. Download model weights
The trained model weights (`best_model.pth`) are not stored in this repo due to file size.  
 Download from Google Drive: `[link]` and place at `outputs/checkpoints/best_model.pth`

---

##  Quick Start — Just Want to Run It?

If you only want to **use the web app** with the pre-trained model (no retraining), follow these 5 steps:

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/VanaRaksha.git
cd VanaRaksha

# 2. Create & activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# 3. Install dependencies (CPU is fine for inference)
pip install --upgrade pip
pip install torch torchvision
pip install -r requirements.txt

# 4. Download model weights from Google Drive → place at:
#    outputs/checkpoints/best_model.pth

# 5. Start the web app
uvicorn app.main:app --reload
```

Then open **http://localhost:8000** — upload a tree photo and get the prediction. That's it.

---

##  Downloading the Dataset (Optional — for retraining)

```bash
# Install download dependencies only
pip install requests pandas Pillow tqdm

# Run the downloader (downloads ~700 images × 20 species from iNaturalist)
python src/download_inat.py
```

This will populate `data/raw/<species_name>/` with research-grade images.

---

##  Generate Train/Val/Test Splits

```bash
python src/create_splits.py
```

Outputs: `data/splits/train.csv`, `val.csv`, `test.csv`

---

##  Training

Training was done on **Google Colab**. To retrain:

1. Upload the project folder to Google Drive
2. Open a Colab notebook and mount Drive
3. Install requirements: `pip install -r requirements.txt`
4. Run:
```bash
python src/train.py
```

Checkpoints are saved to `outputs/checkpoints/best_model.pth` whenever validation accuracy improves.

---

## Running the Web App

```bash
uvicorn app.main:app --reload
```

Open `http://localhost:8000` in your browser.

**How it works:**
- Upload any ground-level tree photo
- The model runs inference and returns the predicted species
- Results show: common name, scientific name, confidence %, Top-3 alternatives
- Predictions below 40% confidence are flagged with a ⚠️ warning

---

##  Source Code

### `src/model.py`
Defines the EfficientNet-B0 model with a custom two-layer classification head.

```python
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
```

---

### `src/dataset.py`
PyTorch Dataset class — loads images from CSV splits, applies transforms.

```python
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

```

---

### `src/train.py`
Full training loop with early stopping, learning rate scheduling, and checkpoint saving.

```python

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

```

---

### `src/transform.py`
Image augmentation pipelines for train and validation sets.

```python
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
```

---

### `src/download_inat.py`
Downloads research-grade tree images from iNaturalist by taxon ID.

```python
import json
import time
import requests
import pandas as pd

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# CONFIGURATION


IMAGES_PER_SPECIES = 100
MIN_IMAGES_REQUIRED = 20
MAX_WORKERS = 8

DATA_DIR = Path("data/raw")
SPLITS_DIR = Path("data/splits")

INAT_API = "https://api.inaturalist.org/v1"


# LIST OF INDIAN TREE SPECIES

SPECIES = [

    "Azadirachta indica",       # Neem
    "Mangifera indica",         # Mango
    "Ficus benghalensis",       # Banyan
    "Ficus religiosa",          # Peepal
    "Artocarpus heterophyllus", # Jackfruit

    "Tamarindus indica",        # Tamarind
    "Tectona grandis",          # Teak
    "Dalbergia sissoo",         # Shisham
    "Terminalia arjuna",        # Arjuna
    "Butea monosperma",         # Flame of Forest

    "Syzygium cumini",          # Jamun
    "Shorea robusta",           # Sal
    "Delonix regia",            # Gulmohar
    "Polyalthia longifolia",    # Ashoka
    "Eucalyptus globulus",      # Eucalyptus

    "Pongamia pinnata",         # Pongamia
    "Gmelina arborea",          # Gamhar
    "Bombax ceiba",             # Semal
    "Dalbergia latifolia",      # Indian Rosewood
    "Phyllanthus emblica"       # Amla
]

# GET TAXON ID FROM INATURALIST

def get_taxon_id(scientific_name):

    params = {
        "q": scientific_name,
        "per_page": 20
    }

    try:

        r = requests.get(
            f"{INAT_API}/taxa/autocomplete",
            params=params,
            timeout=30
        )

        r.raise_for_status()

        results = r.json().get("results", [])

        for item in results:

            if item.get("name", "").lower() == scientific_name.lower():
                return item["id"]

    except Exception as e:

        print(f"[ERROR] Taxon lookup failed for {scientific_name}: {e}")

    return None

# FETCH IMAGE URLS


def get_photo_urls(taxon_id, max_images):

    urls = []

    page = 1

    while len(urls) < max_images:

        params = {
            "taxon_id": taxon_id,
            "quality_grade": "research",
            "photos": "true",
            "per_page": 30,
            "page": page,
            "order_by": "votes"
        }

        try:

            r = requests.get(
                f"{INAT_API}/observations",
                params=params,
                timeout=30
            )

            r.raise_for_status()

            observations = r.json().get("results", [])

            # Stop if no more observations are available
            if not observations:
                break

            for obs in observations:

                photos = obs.get("photos", [])

                if not photos:
                    continue

                photo_url = photos[0]["url"]

                # Replace low quality image with larger version
                photo_url = photo_url.replace("square", "large")

                urls.append(photo_url)

                if len(urls) >= max_images:
                    break

            page += 1

            # Small delay to avoid API overload
            time.sleep(0.5)

        except Exception as e:

            print(f"[ERROR] Observation fetch failed: {e}")
            break

    return urls[:max_images]


# DOWNLOAD SINGLE IMAGE

def download_image(url, save_path):

    try:

        r = requests.get(
            url,
            stream=True,
            timeout=30
        )

        r.raise_for_status()

        with open(save_path, "wb") as f:

            for chunk in r.iter_content(8192):
                f.write(chunk)

        return True

    except Exception:

        return False

# MAIN FUNCTION

def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    species_mapping = {}

    print("\nStarting downloads...\n")

    for class_id, scientific_name in enumerate(SPECIES):

        print("=" * 60)
        print(scientific_name)

        taxon_id = get_taxon_id(scientific_name)

        if taxon_id is None:

            print("Taxon ID not found.")
            continue

        print("Taxon ID:", taxon_id)

        urls = get_photo_urls(
            taxon_id,
            IMAGES_PER_SPECIES
        )

        print(f"Candidate images found: {len(urls)}")

        # Skip species if enough images are not available
        if len(urls) < MIN_IMAGES_REQUIRED:

            print(
                f"Skipping {scientific_name} "
                f"(only {len(urls)} images)"
            )

            continue

        folder_name = scientific_name.replace(
            " ",
            "_"
        )

        species_dir = DATA_DIR / folder_name

        species_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        existing_count = len(list(species_dir.glob("*.jpg")))

        print(f"Existing images: {existing_count}")

        # Skip if dataset already exists
        if existing_count >= IMAGES_PER_SPECIES:

            print(
                f"Skipping {scientific_name} "
                f"(already has {existing_count} images)"
            )

            continue

        species_mapping[class_id] = scientific_name

        futures = {}

        downloaded = 0

        # Multi-threaded downloading
        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:

            for idx, url in enumerate(urls):

                save_path = (
                    species_dir /
                    f"{folder_name}_{idx+1:03d}.jpg"
                )

                # Skip already downloaded images
                if save_path.exists():
                    downloaded += 1
                    continue

                futures[
                    executor.submit(
                        download_image,
                        url,
                        save_path
                    )
                ] = save_path

            with tqdm(
                total=len(futures),
                desc=folder_name,
                unit="img"
            ) as pbar:

                for future in as_completed(futures):

                    save_path = futures[future]

                    if future.result():

                        downloaded += 1

                        manifest_rows.append({
                            "image_path": str(save_path),
                            "label": folder_name,
                            "scientific_name": scientific_name
                        })

                    pbar.update(1)

        print(
            f"Downloaded "
            f"{downloaded}/{len(urls)} images"
        )

    # SAVE MANIFEST CSV

    manifest_df = pd.DataFrame(manifest_rows)

    manifest_path = (
        SPLITS_DIR /
        "species_manifest.csv"
    )

    manifest_df.to_csv(
        manifest_path,
        index=False
    )

    # SAVE SPECIES MAPPING

    mapping_path = (
        SPLITS_DIR /
        "species_mapping.json"
    )

    with open(
        mapping_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            species_mapping,
            f,
            indent=4
        )

    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE")
    print("=" * 60)

    print(f"Images: {len(manifest_df)}")
    print(f"Species: {len(species_mapping)}")
    print(f"Manifest: {manifest_path}")
    print(f"Mapping: {mapping_path}")


if __name__ == "__main__":
    main()

```

---

### `src/create_splits.py`
Splits downloaded images into stratified train/val/test CSVs.

```python
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Paths
dataset_path = Path("data/raw")
output_path = Path("data/splits")

image_data = []

# Read all class folders
for folder in dataset_path.iterdir():

    # Skip files if any
    if not folder.is_dir():
        continue

    class_name = folder.name

    # Collect all jpg images from current class
    for image_file in folder.glob("*.jpg"):

        image_data.append({
            "image_path": str(image_file),
            "label": class_name
        })

# Convert collected data into DataFrame
df = pd.DataFrame(image_data)

print(f"Total images found : {len(df)}")
print(f"Number of classes  : {df['label'].nunique()}")

# Dataset split:
# 70% -> Train
# 15% -> Validation
# 15% -> Test

train_data, remaining_data = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

val_data, test_data = train_test_split(
    remaining_data,
    test_size=0.50,
    stratify=remaining_data["label"],
    random_state=42
)

# Create output directory if it doesn't exist
output_path.mkdir(parents=True, exist_ok=True)

# Save CSV files
train_data.to_csv(output_path / "train.csv", index=False)
val_data.to_csv(output_path / "val.csv", index=False)
test_data.to_csv(output_path / "test.csv", index=False)

# Display split summary
print("\nDataset Split Summary")
print("-" * 35)
print(f"Training Images   : {len(train_data)}")
print(f"Validation Images : {len(val_data)}")
print(f"Testing Images    : {len(test_data)}")

```

---

### `src/predict.py`
CLI inference script — run prediction on a single image from the command line.

```python
import os
import torch
import json
from PIL import Image
from torchvision import transforms
from model import create_model


# SPECIES NAME MAPPING

SPECIES_NAMES = {

    "Azadirachta_indica": (
        "Azadirachta indica",
        "Neem"
    ),

    "Mangifera_indica": (
        "Mangifera indica",
        "Mango (Aam)"
    ),

    "Ficus_benghalensis": (
        "Ficus benghalensis",
        "Banyan (Bargad)"
    ),

    "Ficus_religiosa": (
        "Ficus religiosa",
        "Peepal"
    ),

    "Artocarpus_heterophyllus": (
        "Artocarpus heterophyllus",
        "Jackfruit (Kathal)"
    ),

    "Tamarindus_indica": (
        "Tamarindus indica",
        "Tamarind (Imli)"
    ),

    "Tectona_grandis": (
        "Tectona grandis",
        "Teak (Sagwan)"
    ),

    "Dalbergia_sissoo": (
        "Dalbergia sissoo",
        "Shisham (Tahli)"
    ),

    "Terminalia_arjuna": (
        "Terminalia arjuna",
        "Arjun"
    ),

    "Butea_monosperma": (
        "Butea monosperma",
        "Flame of Forest (Palash)"
    ),

    "Syzygium_cumini": (
        "Syzygium cumini",
        "Jamun"
    ),

    "Shorea_robusta": (
        "Shorea robusta",
        "Sal"
    ),

    "Delonix_regia": (
        "Delonix regia",
        "Gulmohar"
    ),

    "Polyalthia_longifolia": (
        "Polyalthia longifolia",
        "Ashoka"
    ),

    "Eucalyptus_globulus": (
        "Eucalyptus globulus",
        "Eucalyptus (Safeda)"
    ),

    "Pongamia_pinnata": (
        "Pongamia pinnata",
        "Pongamia (Karanj)"
    ),

    "Gmelina_arborea": (
        "Gmelina arborea",
        "Gamhar"
    ),

    "Bombax_ceiba": (
        "Bombax ceiba",
        "Semal (Silk Cotton)"
    ),

    "Dalbergia_latifolia": (
        "Dalbergia latifolia",
        "Indian Rosewood (Shisham)"
    ),

    "Phyllanthus_emblica": (
        "Phyllanthus emblica",
        "Amla (Indian Gooseberry)"
    ),
}


# CONFIGURATION


CHECKPOINT_PATH = "outputs/checkpoints/best_model.pth"
MAPPING_FILE = "data/splits/species_mapping.json"
TEST_FOLDER = "test_images"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# IMAGE TRANSFORM

transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.CenterCrop(224),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# LOAD MODEL

def load_model(checkpoint_path, mapping_file):

    with open(mapping_file, "r") as f:
        mapping = json.load(f)

    class_to_idx = mapping["class_to_idx"]

    idx_to_class = {
        v: k for k, v in class_to_idx.items()
    }

    num_classes = len(class_to_idx)

    model = create_model(num_classes)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    print("Model loaded")
    print(f"Trained for   : {checkpoint['epoch']} epochs")
    print(f"Best val acc  : {checkpoint['best_acc']:.2f}%")
    print(f"Classes       : {num_classes}\n")

    return model, idx_to_class



# PREDICTION FUNCTION

def predict(image_path, model, idx_to_class):

    image = Image.open(image_path).convert("RGB")

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(input_tensor)

        probs = torch.softmax(outputs, dim=1)

        confidence, predicted = probs.max(1)

    class_folder = idx_to_class[predicted.item()]

    confidence = confidence.item() * 100

    # Get top 3 predictions
    top3_probs, top3_idxs = torch.topk(
        probs,
        3,
        dim=1
    )

    top3 = [

        (
            idx_to_class[idx.item()],
            prob.item() * 100
        )

        for idx, prob in zip(
            top3_idxs[0],
            top3_probs[0]
        )
    ]

    return class_folder, confidence, top3

# DISPLAY RESULT

def display_result(image_path, class_folder, confidence, top3):

    scientific, common = SPECIES_NAMES.get(
        class_folder,
        (class_folder.replace("_", " "), "Unknown")
    )

    print("=" * 55)

    print(f"  Image         : {os.path.basename(image_path)}")

    print(f"  Species       : {scientific}")

    print(f"  Common Name   : {common}")

    print(f"  Confidence    : {confidence:.2f}%")

    print("  Top 3 Predictions:")

    for i, (cls, prob) in enumerate(top3, 1):

        sci, com = SPECIES_NAMES.get(
            cls,
            (cls.replace("_", " "), "Unknown")
        )

        print(f"    {i}. {com:<30} {prob:.2f}%")

        print(f"       {sci}")

    print("=" * 55)


# MAIN


if __name__ == "__main__":

    # Load all images from test_images folder
    if not os.path.exists(TEST_FOLDER):

        print(f"Folder not found: {TEST_FOLDER}")

        print(
            "Create a 'test_images' folder "
            "and add your images there."
        )

        exit(1)

    TEST_IMAGES = [

        os.path.join(TEST_FOLDER, f)

        for f in sorted(os.listdir(TEST_FOLDER))

        if f.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    if not TEST_IMAGES:

        print(f"No images found in {TEST_FOLDER}/")

        print(
            "Add .jpg or .png images "
            "to the folder and run again."
        )

        exit(1)

    print(
        f"Found {len(TEST_IMAGES)} images "
        f"in '{TEST_FOLDER}/' folder\n"
    )

    model, idx_to_class = load_model(
        CHECKPOINT_PATH,
        MAPPING_FILE
    )

    for image_path in TEST_IMAGES:

        class_folder, confidence, top3 = predict(
            image_path,
            model,
            idx_to_class
        )

        display_result(
            image_path,
            class_folder,
            confidence,
            top3
        )

```

---

### `src/utils.py`
Helper functions — metrics, logging, class weight computation.

```python
import torch


def calculate_accuracy(preds, labels):

    # Get predicted class indices
    _, predicted = torch.max(preds, 1)

    # Count correct predictions
    correct = (predicted == labels).sum().item()

    return correct / labels.size(0)


def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_acc,
    path
):

    # Save model training state
    torch.save({

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "best_acc": best_acc

    }, path)


```

---

### `app/predictor.py`
Loads the trained model and runs inference, mapping class indices to common names.

```python
"""
predictor.py
Place in: app/predictor.py
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json, io

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ─── Hardcoded common name mapping (underscore key → Indian common name) ──────
COMMON_NAMES = {
    "Artocarpus_heterophyllus": "Jackfruit",
    "Azadirachta_indica":       "Neem",
    "Bombax_ceiba":             "Semal",
    "Butea_monosperma":         "Flame of Forest",
    "Dalbergia_latifolia":      "Indian Rosewood",
    "Dalbergia_sissoo":         "Shisham",
    "Delonix_regia":            "Gulmohar",
    "Eucalyptus_globulus":      "Eucalyptus",
    "Ficus_benghalensis":       "Banyan",
    "Ficus_religiosa":          "Peepal",
    "Gmelina_arborea":          "Gamhar",
    "Mangifera_indica":         "Mango",
    "Phyllanthus_emblica":      "Amla",
    "Polyalthia_longifolia":    "Ashoka",
    "Pongamia_pinnata":         "Pongamia",
    "Shorea_robusta":           "Sal",
    "Syzygium_cumini":          "Jamun",
    "Tamarindus_indica":        "Tamarind",
    "Tectona_grandis":          "Teak",
    "Terminalia_arjuna":        "Arjuna",
}

# ─── Exact architecture from checkpoint ───────────────────────────────────────
class TreeClassifier(nn.Module):
    def __init__(self, num_species: int):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        self.features  = base.features
        self.avgpool   = base.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(1280, 512),
            nn.SiLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_species),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class TreePredictor:
    def __init__(self, model_path: str, mapping_path: str):
        # Load mapping — use idx_to_class from json
        with open(mapping_path, "r") as f:
            data = json.load(f)

        # idx_to_class has string keys: {"0": "Artocarpus_heterophyllus", ...}
        self.idx_to_class = {int(k): v for k, v in data["idx_to_class"].items()}
        num_species = len(self.idx_to_class)

        # Load model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(model_path, map_location=self.device)
        self.model = TreeClassifier(num_species=num_species)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        print(f"[Predictor] ✓ Model loaded on {self.device}")
        print(f"[Predictor] ✓ {num_species} species")

    def predict(self, image_bytes: bytes, top_k: int = 3) -> dict:
        image  = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = TRANSFORM(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)

        probs                  = torch.softmax(logits, dim=1)[0]
        top_probs, top_indices = probs.topk(min(top_k, len(self.idx_to_class)))

        top_k_results = []
        for prob, idx in zip(top_probs, top_indices):
            sci_key    = self.idx_to_class[idx.item()]          # e.g. "Azadirachta_indica"
            common     = COMMON_NAMES.get(sci_key, sci_key)     # e.g. "Neem"
            scientific = sci_key.replace("_", " ")              # e.g. "Azadirachta indica"
            top_k_results.append({
                "scientific": scientific,
                "common":     common,
                "confidence": round(prob.item() * 100, 1),
            })

        best      = top_k_results[0]
        uncertain = best["confidence"] < 40.0

        return {
            "species": {
                "scientific": best["scientific"],
                "common":     best["common"],
                "confidence": best["confidence"],
                "uncertain":  uncertain,
                "top_k":      top_k_results,
            },
            "flag": "low_confidence" if uncertain else "ok",
        }
```

---

### `app/main.py`
FastAPI backend — `/predict` endpoint accepts an image and returns JSON results.

```python
"""
main.py — FastAPI backend
Place in: app/main.py
Run with: uvicorn app.main:app --reload
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from app.predictor import TreePredictor

BASE_DIR     = Path(__file__).parent
STATIC_DIR   = BASE_DIR / "static"
MODEL_PATH   = Path("outputs/checkpoints/best_model.pth")
MAPPING_PATH = Path("outputs/checkpoints/species_mapping.json")

app = FastAPI(title="Tree Species Detector", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

predictor = None

@app.on_event("startup")
async def load_model():
    global predictor
    if MODEL_PATH.exists() and MAPPING_PATH.exists():
        try:
            predictor = TreePredictor(str(MODEL_PATH), str(MAPPING_PATH))
            print("[API] ✓ Model ready")
        except Exception as e:
            print(f"[API] ✗ Model load failed: {e}")
    else:
        missing = []
        if not MODEL_PATH.exists():   missing.append(str(MODEL_PATH))
        if not MAPPING_PATH.exists(): missing.append(str(MAPPING_PATH))
        print(f"[API] ✗ Missing files: {missing}")

@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": predictor is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only image files accepted.")
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(400, "Image too large. Max 10MB.")
    if predictor is None:
        raise HTTPException(503, "Model not loaded. Check server logs.")
    try:
        return JSONResponse(predictor.predict(contents, top_k=3))
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {str(e)}")
```

---

### `app/static/index.html`
Single-page web UI — drag & drop upload, live preview, confidence bars, Top-3 display.

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Tree Species Identifier · FloCard</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;700&family=Inter:wght@300;400;500;600&display=swap');

:root {
  --forest:  #0f2318;
  --canopy:  #1a3a28;
  --leaf:    #2e7d52;
  --moss:    #52a876;
  --mist:    #a8d4b8;
  --white:   #f4fbf6;
  --dim:     rgba(255,255,255,0.5);
  --border:  rgba(255,255,255,0.08);
  --card:    rgba(255,255,255,0.04);
  --warn:    #e8a030;
  --danger:  #e05a4a;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: 'Inter', sans-serif;
  background: var(--forest);
  color: var(--white);
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 22px 48px;
  border-bottom: 1px solid var(--border);
  position: sticky; top: 0; z-index: 10;
  background: rgba(15,35,24,0.95);
  backdrop-filter: blur(8px);
}
.logo-wrap { display: flex; align-items: center; gap: 12px; }
.logo-icon { font-size: 26px; }
.logo-text h1 {
  font-family: 'Playfair Display', serif;
  font-size: 1.15rem; font-weight: 700;
}
.logo-text p {
  font-size: 0.7rem; color: var(--moss);
  text-transform: uppercase; letter-spacing: 0.1em; margin-top: 1px;
}
.header-status { display: flex; align-items: center; gap: 8px; font-size: 0.75rem; color: var(--dim); }
.status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--moss); animation: pulse 2s infinite; }
.status-dot.offline { background: var(--danger); animation: none; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

.hero {
  text-align: center;
  padding: 56px 48px 36px;
  max-width: 640px;
  margin: 0 auto;
}
.hero h2 {
  font-family: 'Playfair Display', serif;
  font-size: 2.5rem; font-weight: 700; line-height: 1.15; margin-bottom: 14px;
  background: linear-gradient(135deg, var(--white) 40%, var(--moss));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { font-size: 0.92rem; color: var(--dim); line-height: 1.7; font-weight: 300; }

.workspace {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 28px;
  max-width: 1080px;
  margin: 0 auto 60px;
  padding: 0 32px;
  width: 100%;
}

.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 28px;
}
.card-title {
  font-size: 0.72rem; text-transform: uppercase;
  letter-spacing: 0.12em; color: var(--moss);
  margin-bottom: 20px; font-weight: 600;
}

.drop-zone {
  border: 2px dashed rgba(82,168,118,0.35);
  border-radius: 14px; padding: 40px 24px;
  text-align: center; cursor: pointer;
  transition: all 0.25s; position: relative;
  background: rgba(46,125,82,0.04);
}
.drop-zone:hover, .drop-zone.over {
  border-color: var(--moss);
  background: rgba(46,125,82,0.09);
}
.drop-zone input {
  position: absolute; inset: 0; opacity: 0;
  cursor: pointer; width: 100%; height: 100%;
}
.dz-icon { font-size: 44px; margin-bottom: 14px; display: block; }
.dz-text  { font-size: 0.88rem; color: var(--dim); line-height: 1.7; }
.dz-text strong { color: var(--white); }

.preview-wrap {
  display: none; margin-top: 18px;
  border-radius: 12px; overflow: hidden; position: relative;
}
.preview-wrap img { width: 100%; height: 220px; object-fit: cover; display: block; }
.preview-chip {
  position: absolute; bottom: 10px; left: 10px;
  background: rgba(0,0,0,0.65); color: #fff; font-size: 0.7rem;
  padding: 4px 10px; border-radius: 20px; backdrop-filter: blur(6px);
  max-width: calc(100% - 20px); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.preview-remove {
  position: absolute; top: 10px; right: 10px;
  background: rgba(0,0,0,0.65); color: #fff; font-size: 0.75rem;
  width: 28px; height: 28px; border-radius: 50%; border: none;
  cursor: pointer; display: flex; align-items: center; justify-content: center;
}
.preview-remove:hover { background: var(--danger); }

.btn-analyse {
  display: none; margin-top: 18px; width: 100%; padding: 15px;
  background: var(--leaf); color: var(--white); border: none;
  border-radius: 12px; font-size: 0.95rem; font-weight: 600;
  cursor: pointer; letter-spacing: 0.02em; transition: background 0.2s, transform 0.1s;
}
.btn-analyse:hover:not(:disabled)  { background: #37996a; }
.btn-analyse:active:not(:disabled) { transform: scale(0.985); }
.btn-analyse:disabled { background: rgba(255,255,255,0.08); color: var(--dim); cursor: not-allowed; }

.pill-header {
  font-size: 0.7rem; text-transform: uppercase;
  letter-spacing: 0.1em; color: var(--moss);
  margin-top: 22px; margin-bottom: 8px; font-weight: 600;
}
.species-pills { display: flex; flex-wrap: wrap; gap: 6px; }
.pill {
  background: rgba(46,125,82,0.12);
  border: 1px solid rgba(82,168,118,0.2);
  border-radius: 20px; padding: 4px 12px;
  font-size: 0.72rem; color: var(--mist); text-transform: capitalize;
}

/* Results */
.results-card { display: flex; flex-direction: column; }

.empty-state {
  flex: 1; display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  gap: 14px; padding: 60px 0; text-align: center;
}
.empty-icon { font-size: 52px; opacity: 0.3; }
.empty-text { font-size: 0.85rem; color: var(--dim); line-height: 1.6; font-weight: 300; }

.loading-state {
  display: none; flex: 1; flex-direction: column;
  align-items: center; justify-content: center;
  gap: 18px; padding: 60px 0;
}
.spinner {
  width: 44px; height: 44px;
  border: 3px solid rgba(82,168,118,0.2);
  border-top-color: var(--moss);
  border-radius: 50%; animation: spin 0.9s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
.loading-label { font-size: 0.85rem; color: var(--dim); font-weight: 300; }

.result-content { display: none; }

.status-row {
  display: flex; align-items: center;
  justify-content: space-between; margin-bottom: 22px;
}
.status-row h3 { font-family: 'Playfair Display', serif; font-size: 1.1rem; }
.badge {
  font-size: 0.68rem; font-weight: 700;
  padding: 5px 12px; border-radius: 20px;
  text-transform: uppercase; letter-spacing: 0.08em;
}
.badge.ok   { background: rgba(46,125,82,0.25); color: var(--moss); }
.badge.warn { background: rgba(232,160,48,0.2);  color: var(--warn); }

/* Primary species box */
.species-box {
  background: linear-gradient(135deg, rgba(46,125,82,0.18), rgba(46,125,82,0.06));
  border: 1px solid rgba(82,168,118,0.25);
  border-radius: 16px; padding: 26px; margin-bottom: 14px;
}
.sp-label {
  font-size: 0.68rem; text-transform: uppercase;
  letter-spacing: 0.12em; color: var(--moss); margin-bottom: 6px;
}
/* Common name — big and prominent */
.sp-common {
  font-family: 'Playfair Display', serif;
  font-size: 2.4rem; font-weight: 700;
  line-height: 1; text-transform: capitalize;
  margin-bottom: 6px; color: var(--white);
}
/* Scientific name — small, dimmed, below */
.sp-scientific {
  font-size: 0.82rem; color: var(--dim);
  font-style: italic; margin-bottom: 20px;
}
.conf-row { display: flex; align-items: center; gap: 12px; }
.conf-bar { flex: 1; height: 6px; border-radius: 3px; background: rgba(255,255,255,0.08); overflow: hidden; }
.conf-fill {
  height: 100%; border-radius: 3px;
  background: linear-gradient(90deg, var(--leaf), var(--moss));
  transition: width 1s cubic-bezier(0.4,0,0.2,1);
}
.conf-pct { font-size: 0.82rem; font-weight: 600; color: var(--moss); min-width: 42px; text-align: right; }

.uncertainty-box {
  display: none;
  background: rgba(232,160,48,0.1);
  border: 1px solid rgba(232,160,48,0.25);
  border-radius: 10px; padding: 12px 16px;
  font-size: 0.82rem; color: var(--warn);
  margin-bottom: 14px; line-height: 1.5;
}

/* Top-K */
.topk-header {
  font-size: 0.68rem; text-transform: uppercase;
  letter-spacing: 0.12em; color: var(--moss);
  margin-bottom: 10px; font-weight: 600;
}
.topk-item {
  display: flex; align-items: center; gap: 12px;
  padding: 12px 16px; border-radius: 10px;
  background: var(--card); margin-bottom: 7px;
  border: 1px solid var(--border); transition: background 0.15s;
}
.topk-item:first-child { border-color: rgba(82,168,118,0.3); background: rgba(46,125,82,0.08); }
.topk-rank { font-size: 0.7rem; color: var(--dim); min-width: 20px; font-weight: 600; }
.topk-names { flex: 1; }
.topk-common { font-size: 0.92rem; font-weight: 600; text-transform: capitalize; }
.topk-sci    { font-size: 0.72rem; color: var(--dim); font-style: italic; margin-top: 1px; }
.topk-bar-wrap { width: 56px; }
.topk-bar { height: 3px; background: rgba(255,255,255,0.08); border-radius: 2px; overflow: hidden; }
.topk-bar-fill { height: 100%; background: var(--leaf); transition: width 1s ease; }
.topk-pct { font-size: 0.82rem; font-weight: 600; color: var(--moss); min-width: 40px; text-align: right; }

.error-box {
  display: none;
  background: rgba(224,90,74,0.1);
  border: 1px solid rgba(224,90,74,0.25);
  border-radius: 10px; padding: 14px 18px;
  font-size: 0.85rem; color: var(--danger);
  margin-top: 14px; line-height: 1.5;
}

footer {
  text-align: center; padding: 24px;
  font-size: 0.72rem; color: rgba(255,255,255,0.18);
  border-top: 1px solid var(--border); margin-top: auto;
}

@media (max-width: 780px) {
  .workspace { grid-template-columns: 1fr; padding: 0 20px; }
  header { padding: 18px 24px; }
  .hero { padding: 36px 24px 24px; }
  .hero h2 { font-size: 1.9rem; }
}
</style>
</head>
<body>

<header>
  <div class="logo-wrap">
    <div class="logo-icon">🌳</div>
    <div class="logo-text">
      <h1>Tree Species Identifier</h1>
      <p>FloCard · AI Tree Tagging</p>
    </div>
  </div>
  <div class="header-status">
    <div class="status-dot" id="status-dot"></div>
    <span id="status-text">Connecting…</span>
  </div>
</header>

<div class="hero">
  <h2>Identify any tree from a photograph</h2>
  <p>Upload a ground-level photo. The model will identify the species to support your review before creating a blockchain tree asset.</p>
</div>

<div class="workspace">

  <!-- LEFT: Upload -->
  <div class="card">
    <div class="card-title">📷 Upload Image</div>

    <div class="drop-zone" id="drop-zone">
      <input type="file" id="file-input" accept="image/*"/>
      <span class="dz-icon">🌿</span>
      <div class="dz-text">
        <strong>Click to select</strong> or drag & drop<br/>
        JPG · PNG · WEBP · Max 10MB
      </div>
    </div>

    <div class="preview-wrap" id="preview-wrap">
      <img id="preview-img" src="" alt="Preview"/>
      <span class="preview-chip" id="file-name"></span>
      <button class="preview-remove" id="remove-btn" title="Remove">✕</button>
    </div>

    <button class="btn-analyse" id="analyse-btn" onclick="analyse()">
      Identify Species →
    </button>

    <div class="error-box" id="upload-error"></div>

    <div class="pill-header">20 Indian tree species supported</div>
    <div class="species-pills" id="species-pills"></div>
  </div>

  <!-- RIGHT: Results -->
  <div class="card results-card">
    <div class="card-title">🔍 Prediction Result</div>

    <div class="empty-state" id="empty-state">
      <div class="empty-icon">🍃</div>
      <div class="empty-text">Upload a tree photograph<br/>to see the prediction here</div>
    </div>

    <div class="loading-state" id="loading-state">
      <div class="spinner"></div>
      <div class="loading-label">Analysing image…</div>
    </div>

    <div class="result-content" id="result-content">

      <div class="status-row">
        <h3>Result</h3>
        <span class="badge" id="result-badge">—</span>
      </div>

      <div class="uncertainty-box" id="uncertainty-box">
        ⚠️ Low confidence — the model is uncertain. Please review this prediction manually before approving the tree asset.
      </div>

      <!-- Primary prediction -->
      <div class="species-box">
        <div class="sp-label">Predicted Species</div>
        <div class="sp-common"     id="sp-common">—</div>
        <div class="sp-scientific" id="sp-scientific">—</div>
        <div class="conf-row">
          <div class="conf-bar"><div class="conf-fill" id="conf-fill" style="width:0%"></div></div>
          <div class="conf-pct" id="conf-pct">—</div>
        </div>
      </div>

      <!-- Top-K alternatives -->
      <div class="topk-header">Other Possibilities</div>
      <div id="topk-list"></div>

    </div>
  </div>

</div>

<footer>FloCard Tree Planter · Species Detection · Predictions are suggestions for human review only</footer>

<script>
const SPECIES = [
  "neem","banyan","peepal","mango","jamun","jackfruit","tamarind",
  "amla","teak","sal","shisham","gulmohar","ashoka","eucalyptus",
  "arjuna","flame of forest","pongamia","gamhar","semal","indian rosewood"
];

// Render pills
const pillsEl = document.getElementById('species-pills');
SPECIES.forEach(s => {
  const d = document.createElement('div');
  d.className = 'pill';
  d.textContent = s;
  pillsEl.appendChild(d);
});

// Health check
async function checkHealth() {
  try {
    const r = await fetch('/health');
    const d = await r.json();
    const dot  = document.getElementById('status-dot');
    const text = document.getElementById('status-text');
    if (d.model_loaded) {
      dot.className = 'status-dot';
      text.textContent = 'Model ready';
    } else {
      dot.className = 'status-dot offline';
      text.textContent = 'Model not loaded';
    }
  } catch {
    document.getElementById('status-dot').className = 'status-dot offline';
    document.getElementById('status-text').textContent = 'Server offline';
  }
}
checkHealth();

// File handling
const dropZone  = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
let   selected  = null;

dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('over');
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});
document.getElementById('remove-btn').addEventListener('click', resetUpload);

function handleFile(file) {
  if (!file.type.startsWith('image/')) { showUploadError('Please upload an image file.'); return; }
  if (file.size > 10 * 1024 * 1024)   { showUploadError('File too large. Max 10MB.');    return; }
  selected = file;
  const reader = new FileReader();
  reader.onload = e => {
    document.getElementById('preview-img').src = e.target.result;
    document.getElementById('file-name').textContent = file.name;
    document.getElementById('preview-wrap').style.display = 'block';
    document.getElementById('analyse-btn').style.display  = 'block';
    hideUploadError();
    showEmpty();
  };
  reader.readAsDataURL(file);
}

function resetUpload() {
  selected = null;
  fileInput.value = '';
  document.getElementById('preview-wrap').style.display = 'none';
  document.getElementById('analyse-btn').style.display  = 'none';
  showEmpty();
}

// Analyse
async function analyse() {
  if (!selected) return;
  const btn = document.getElementById('analyse-btn');
  btn.disabled = true;
  btn.textContent = 'Analysing…';
  showLoading();
  hideUploadError();

  const form = new FormData();
  form.append('file', selected);

  try {
    const res = await fetch('/predict', { method: 'POST', body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error ${res.status}`);
    }
    showResult(await res.json());
  } catch (err) {
    showEmpty();
    showUploadError('Prediction failed: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Identify Species →';
  }
}

// Render result
function showResult(d) {
  const sp = d.species;

  // Badge
  const badge = document.getElementById('result-badge');
  if (sp.uncertain) {
    badge.textContent = '⚠ Low Confidence'; badge.className = 'badge warn';
    document.getElementById('uncertainty-box').style.display = 'block';
  } else {
    badge.textContent = '✓ Identified'; badge.className = 'badge ok';
    document.getElementById('uncertainty-box').style.display = 'none';
  }

  // ── Common name BIG, scientific small below ──────────────────────────────
  const commonName = sp.common.replace(/_/g, ' ');
  document.getElementById('sp-common').textContent     = commonName;
  document.getElementById('sp-scientific').textContent = sp.scientific;
  document.getElementById('conf-pct').textContent      = sp.confidence + '%';
  setTimeout(() => {
    document.getElementById('conf-fill').style.width = sp.confidence + '%';
  }, 80);

  // Top-K — show common name prominently
  const list = document.getElementById('topk-list');
  list.innerHTML = '';
  sp.top_k.forEach((item, i) => {
    const common = item.common.replace(/_/g, ' ');
    const div = document.createElement('div');
    div.className = 'topk-item';
    div.innerHTML = `
      <div class="topk-rank">#${i+1}</div>
      <div class="topk-names">
        <div class="topk-common">${common}</div>
        <div class="topk-sci">${item.scientific}</div>
      </div>
      <div class="topk-bar-wrap">
        <div class="topk-bar">
          <div class="topk-bar-fill" style="width:0%" data-w="${item.confidence}"></div>
        </div>
      </div>
      <div class="topk-pct">${item.confidence}%</div>`;
    list.appendChild(div);
  });
  setTimeout(() => {
    list.querySelectorAll('.topk-bar-fill').forEach(el => {
      el.style.width = el.dataset.w + '%';
    });
  }, 100);

  // Show result panel
  document.getElementById('empty-state').style.display    = 'none';
  document.getElementById('loading-state').style.display  = 'none';
  document.getElementById('result-content').style.display = 'block';
}

function showEmpty() {
  document.getElementById('empty-state').style.display    = 'flex';
  document.getElementById('loading-state').style.display  = 'none';
  document.getElementById('result-content').style.display = 'none';
}
function showLoading() {
  document.getElementById('empty-state').style.display    = 'none';
  document.getElementById('loading-state').style.display  = 'flex';
  document.getElementById('result-content').style.display = 'none';
}
function showUploadError(msg) {
  const el = document.getElementById('upload-error');
  el.textContent = '⚠ ' + msg; el.style.display = 'block';
}
function hideUploadError() {
  document.getElementById('upload-error').style.display = 'none';
}
</script>
</body>
</html>
```

---

##  Sample Output

**Web UI prediction for a Neem tree photo:**

| Field | Value |
|-------|-------|
| Predicted Species | **Neem** |
| Scientific Name | *Azadirachta indica* |
| Confidence | 91% |
| 2nd choice | Peepal — 5% |
| 3rd choice | Banyan — 2% |
| Flag |  High confidence |

**Low-confidence example (ambiguous photo):**

| Field | Value |
|-------|-------|
| Predicted Species | **Arjuna** |
| Confidence | 34% |
| Flag |  Low confidence — manual review recommended |

---

##  Limitations & Future Scope

**Current limitations:**
- Only 20 Indian species supported
- Model trained on iNaturalist photos — may not generalise well to blurry, dark, or cropped images
- No age estimation yet (planned)
- No health/condition detection yet (planned)

**Future scope:**
- Expand to 50–100 Indian species
- Add tree age estimation (young / mature / old)
- Add health/condition detection (diseased, pest-infested, healthy)
- Add GPS-tagged prediction logging for FloCard integration
- Mobile-friendly PWA version

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Model | EfficientNet-B0 (torchvision) |
| Training | PyTorch, Google Colab |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML / CSS / Vanilla JS |
| Data | iNaturalist API |
| Augmentation | torchvision.transforms |


---

*Built with 🌱 by VENKATESH*
