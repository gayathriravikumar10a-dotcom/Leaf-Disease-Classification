import json
import random
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)


def get_images(folder):
    extensions = {".jpg", ".jpeg", ".png"}
    return [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]


def main():
    with open(DATA_DIR / "class_names.json", "r") as f:
        class_names = json.load(f)

    splits = ["train", "validation", "test"]
    records = []

    print("\n========== DATASET ANALYSIS ==========\n")

    for split in splits:
        split_dir = DATA_DIR / split

        if not split_dir.exists():
            raise FileNotFoundError(f"Missing folder: {split_dir}")

        total = 0

        for class_name in class_names:
            class_dir = split_dir / class_name

            count = len(get_images(class_dir)) if class_dir.exists() else 0

            records.append({
                "Split": split,
                "Class": class_name,
                "Image_Count": count
            })

            total += count

        print(f"{split.upper()} images: {total}")

    df = pd.DataFrame(records)

    # Save image count report
    csv_path = OUTPUT_DIR / "dataset_summary.csv"
    df.to_csv(csv_path, index=False)

    # Print class distribution
    print("\nTRAINING CLASS DISTRIBUTION\n")

    train_df = df[df["Split"] == "train"].copy()
    train_df = train_df.sort_values("Image_Count", ascending=False)

    print(train_df[["Class", "Image_Count"]].to_string(index=False))

    # 1. Class distribution graph
    plt.figure(figsize=(14, 12))

    plt.barh(
        train_df["Class"],
        train_df["Image_Count"]
    )

    plt.xlabel("Number of Images")
    plt.ylabel("Plant Disease Category")
    plt.title("PlantVillage Training Dataset Class Distribution")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "class_distribution.png",
        dpi=300
    )
    plt.close()

    print("\nSaved class distribution graph.")

    # 2. Sample image visualization
    samples = []

    for class_name in class_names:
        class_dir = DATA_DIR / "train" / class_name

        if class_dir.exists():
            images = get_images(class_dir)

            if images:
                samples.append((class_name, random.choice(images)))

    columns = 4
    rows = (len(samples) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 3.5)
    )

    axes = axes.flatten()

    for ax, (class_name, image_path) in zip(axes, samples):
        with Image.open(image_path) as image:
            ax.imshow(image.convert("RGB"))

        ax.set_title(
            class_name.replace("___", "\n"),
            fontsize=8
        )
        ax.axis("off")

    for ax in axes[len(samples):]:
        ax.axis("off")

    plt.suptitle(
        "Sample Images from PlantVillage Dataset",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "sample_leaf_images.png",
        dpi=200
    )
    plt.close()

    print("Saved sample leaf images graph.")

    # 3. Split comparison graph
    split_totals = df.groupby("Split")["Image_Count"].sum()

    plt.figure(figsize=(8, 5))

    plt.bar(
        split_totals.index,
        split_totals.values
    )

    plt.title("Dataset Split Distribution")
    plt.xlabel("Dataset Split")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "split_distribution.png",
        dpi=300
    )
    plt.close()

    # 4. Verify dataset
    print("\n========== VERIFICATION ==========")

    for split in splits:
        split_df = df[df["Split"] == split]

        empty_classes = split_df[
            split_df["Image_Count"] == 0
        ]["Class"].tolist()

        print(
            f"{split}: "
            f"{split_df['Image_Count'].sum()} images, "
            f"{len(empty_classes)} empty classes"
        )

        if empty_classes:
            print("Empty classes:", empty_classes)

    print("\nNumber of classes:", len(class_names))
    print("CSV report:", csv_path)
    print("Graphs:", GRAPH_DIR)

    print("\nDATASET ANALYSIS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
