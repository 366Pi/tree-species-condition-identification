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
