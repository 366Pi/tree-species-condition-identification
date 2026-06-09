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
