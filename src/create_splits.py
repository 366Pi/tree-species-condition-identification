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
