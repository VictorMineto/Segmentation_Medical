
from pathlib import Path
import random
import shutil
import json

PROJECT_ROOT = Path(__file__).resolve().parent

SOURCE_DIR = PROJECT_ROOT / "MR-dataset"
OUTPUT_DIR = PROJECT_ROOT / "MR-dataset-split"

SEED = 42

# Find the images and masks in the source directory
images = {
    p.name.removesuffix("-src.nii.gz"): p
    for p in SOURCE_DIR.glob("*-src.nii.gz")
}

masks = {
    p.name.removesuffix("-mask.nii.gz"): p
    for p in SOURCE_DIR.glob("*-mask.nii.gz")
}

SPLITS_FILE = OUTPUT_DIR / "splits.json"

if SPLITS_FILE.exists():
    # Reuse the exact same split
    with open(SPLITS_FILE, "r") as f:
        splits = json.load(f)

    print("Using existing patient splits")

else:
    # Generate the split only once
    patients = sorted(images.keys())

    random.seed(SEED)
    random.shuffle(patients)

    splits = {
        "train": patients[:14],
        "validation": patients[14:17],
        "test": patients[17:],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(SPLITS_FILE, "w") as f:
        json.dump(splits, f, indent=4)

    print("Created new patient splits")

# Check that the saved split matches the source data
split_ids = [p for group in splits.values() for p in group]

assert len(split_ids) == len(set(split_ids)), \
    "Duplicate patients in splits"

assert set(split_ids) == set(images) == set(masks), \
    "Split IDs and source image/mask IDs do not match"

for split, patient_ids in splits.items():

    image_dir = OUTPUT_DIR / split / "image"
    label_dir = OUTPUT_DIR / split / "label"

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for patient_id in patient_ids:
        shutil.copy2(images[patient_id], image_dir)
        shutil.copy2(masks[patient_id], label_dir)

    print(f"{split}: {len(patient_ids)} patients")
    print(patient_ids)
