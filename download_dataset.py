import json
import shutil
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed"
ARCHIVE_DIR = RAW / "extracted"

BASE_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main"

RAW.mkdir(parents=True, exist_ok=True)
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)


def download_file(url, destination):
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already downloaded: {destination.name}")
        return

    print(f"\nDownloading {destination.name}...")

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))

    with open(destination, "wb") as f:
        with tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=destination.name
        ) as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    progress.update(len(chunk))


def main():
    # 1. Download the original image archive
    zip_path = RAW / "data.zip"

    download_file(
        f"{BASE_URL}/data.zip",
        zip_path
    )

    # 2. Extract archive
    color_dir = ARCHIVE_DIR / "raw" / "color"

    if not color_dir.exists():
        print("\nExtracting image archive...")
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(ARCHIVE_DIR)

    if not color_dir.exists():
        raise FileNotFoundError(
            "Could not locate raw/color after extraction. "
            "Please inspect the extracted archive."
        )

    print("\nImage archive extracted successfully!")

    # 3. Download official split files and leaf grouping
    train_manifest = RAW / "color_train.txt"
    test_manifest = RAW / "color_test.txt"
    leaf_map_file = RAW / "leaf-map.json"

    download_file(
        f"{BASE_URL}/splits/color_train.txt",
        train_manifest
    )

    download_file(
        f"{BASE_URL}/splits/color_test.txt",
        test_manifest
    )

    download_file(
        f"{BASE_URL}/leaf_grouping/leaf-map.json",
        leaf_map_file
    )

    # 4. Load leaf grouping metadata
    with open(leaf_map_file, encoding="utf-8") as f:
        leaf_map = json.load(f)

    def read_manifest(path):
        return [
            line.strip()
            for line in path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

    train_paths = read_manifest(train_manifest)
    test_paths = read_manifest(test_manifest)

    def get_leaf_id(relative_path):
        parts = relative_path.split("/")
        class_name = parts[2]
        filename = parts[3]

        identifier = filename.replace("_final_masked", "")

        if "___" in identifier:
            identifier = identifier.split("___")[-1]

        identifier = identifier.split("copy")[0]

        for extension in [".jpg", ".JPG", ".png", ".PNG"]:
            identifier = identifier.replace(extension, "")

        identifier = identifier.strip()
        key = identifier.lower()

        if key in leaf_map:
            suggestions = leaf_map[key]

            if len(suggestions) == 1:
                return suggestions[0]

            for suggestion in suggestions:
                if class_name in suggestion:
                    return suggestion

        return f"fallback_{identifier}"

    labels = [p.split("/")[2] for p in train_paths]
    groups = [get_leaf_id(p) for p in train_paths]

    # 5. Create grouped validation split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.10,
        random_state=42
    )

    train_indices, val_indices = next(
        splitter.split(
            np.zeros(len(train_paths)),
            labels,
            groups=groups
        )
    )

    # 6. Save class names
    class_names = sorted(
        set(labels) |
        {p.split("/")[2] for p in test_paths}
    )

    with open(OUTPUT / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=4)

    # 7. Save resized images
    def save_split(paths, indices, split_name):
        print(f"\nPreparing {split_name} images...")

        count = 0

        for idx in tqdm(indices, desc=split_name):
            relative_path = paths[int(idx)]
            source = ARCHIVE_DIR / Path(relative_path)

            class_name = relative_path.split("/")[2]
            destination_dir = OUTPUT / split_name / class_name

            destination_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            destination = (
                destination_dir / f"image_{int(idx):06d}.jpg"
            )

            if not source.exists():
                raise FileNotFoundError(
                    f"Missing image: {source}"
                )

            if not destination.exists():
                with Image.open(source) as image:
                    image = image.convert("RGB")
                    image = image.resize((224, 224))
                    image.save(destination, "JPEG", quality=95)

            count += 1

        print(f"{split_name}: {count} images saved")

    save_split(train_paths, train_indices, "train")
    save_split(train_paths, val_indices, "validation")
    save_split(test_paths, range(len(test_paths)), "test")

    # 8. Final summary
    print("\n========== DATASET READY ==========")
    print("Number of classes:", len(class_names))
    print("Training images:", len(train_indices))
    print("Validation images:", len(val_indices))
    print("Testing images:", len(test_paths))
    print("Image size: 224 x 224")
    print("Dataset location:", OUTPUT)

    print("\nAll classes:")
    for name in class_names:
        print(name)

    print("\nSUCCESS: PlantVillage preparation completed!")


if __name__ == "__main__":
    main()
