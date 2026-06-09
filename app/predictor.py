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