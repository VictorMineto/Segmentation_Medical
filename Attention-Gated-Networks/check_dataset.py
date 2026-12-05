"""Audit paired 3D NIfTI MRIs and segmentation masks without editing them.

Usage:
    python check_dataset.py /path/to/MRI_folder

The script searches subfolders recursively and writes reports into the
current working directory: dataset_report.csv and duplicate_files.csv.
"""

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

# Examples: 01-T2SPIR-src.nii.gz, 01-T2SPIR-mask.nii, 01-T2SPIR-mask 2.nii
FILENAME = re.compile(
    r"^(?P<case>.+)-(?P<kind>src|mask)(?P<copy> \d+)?\.nii(?:\.gz)?$",
    re.IGNORECASE,
)


def load_voxels(path):
    """Read actual voxel values, including any NIfTI scale/intercept."""
    return np.asarray(nib.load(str(path)).dataobj)


def select_file(paths):
    """Prefer normal .nii.gz, then normal .nii, then numbered copies."""
    def preference(path):
        match = FILENAME.match(path.name)
        numbered_copy = match.group("copy") is not None
        compressed = path.name.lower().endswith(".nii.gz")
        return (numbered_copy, not compressed, str(path))

    return sorted(paths, key=preference)[0]


def display_values(values):
    return ", ".join(f"{v:g}" for v in values)


def write_csv(filename, headers, rows):
    with open(filename, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing your MRI and mask files")
    args = parser.parse_args()
    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        parser.error(f"Folder does not exist: {folder}")

    grouped = defaultdict(lambda: defaultdict(list))
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        match = FILENAME.match(path.name)
        if match:
            case = match.group("case")
            kind = match.group("kind").lower()
            grouped[case][kind].append(path)

    if not grouped:
        print("No matching files found. Expected names like 01-T2SPIR-src.nii.gz")
        return

    report = []
    duplicates = []
    all_labels = set()
    spacings = Counter()

    for case in sorted(grouped):
        images = grouped[case].get("src", [])
        masks = grouped[case].get("mask", [])
        src_path = select_file(images) if images else None
        mask_path = select_file(masks) if masks else None
        notes = []
        shape = ""
        spacing = ""
        label_values = ""
        label_counts = ""

        if not src_path:
            notes.append("Missing source MRI")
        if not mask_path:
            notes.append("Missing mask")

        for kind, choices in (("src", images), ("mask", masks)):
            if len(choices) <= 1:
                continue
            chosen = select_file(choices)
            try:
                main_nii = nib.load(str(chosen))
                main_data = np.asarray(main_nii.dataobj)
            except Exception as exc:
                notes.append(f"Cannot inspect {kind} duplicates: {exc}")
                continue
            for other in choices:
                if other == chosen:
                    continue
                try:
                    other_nii = nib.load(str(other))
                    same = (
                        main_nii.shape == other_nii.shape
                        and np.allclose(main_nii.affine, other_nii.affine, atol=1e-3)
                        and np.array_equal(main_data, np.asarray(other_nii.dataobj), equal_nan=True)
                    )
                    outcome = "IDENTICAL" if same else "DIFFERENT"
                    if not same:
                        notes.append(f"Nonidentical {kind} copy: {other.name}")
                except Exception as exc:
                    outcome = f"ERROR: {exc}"
                    notes.append(f"Cannot read {kind} copy: {other.name}")
                duplicates.append({
                    "case": case, "type": kind, "selected": str(chosen),
                    "other_copy": str(other), "comparison": outcome,
                })

        if src_path and mask_path:
            try:
                image_nii = nib.load(str(src_path))
                mask_nii = nib.load(str(mask_path))
                shape = str(tuple(image_nii.shape))
                vox_spacing = image_nii.header.get_zooms()[:3]
                spacing = " x ".join(f"{v:.3f}" for v in vox_spacing)
                spacings[tuple(round(float(v), 3) for v in vox_spacing)] += 1

                if len(image_nii.shape) != 3 or len(mask_nii.shape) != 3:
                    notes.append("Expected 3D image and mask")
                if image_nii.shape != mask_nii.shape:
                    notes.append(f"SHAPE MISMATCH: mask {mask_nii.shape}")
                if not np.allclose(image_nii.affine, mask_nii.affine, atol=1e-3):
                    notes.append("AFFINE MISMATCH: image/mask spatial grids differ")
                if not np.allclose(vox_spacing, mask_nii.header.get_zooms()[:3], atol=1e-3):
                    notes.append("VOXEL-SPACING MISMATCH")

                image_data = np.asarray(image_nii.dataobj)
                if not np.isfinite(image_data).all():
                    notes.append("MRI contains NaN or infinity")
                mask_data = np.asarray(mask_nii.dataobj)
                if not np.isfinite(mask_data).all():
                    notes.append("Mask contains NaN or infinity")
                else:
                    values, counts = np.unique(mask_data, return_counts=True)
                    all_labels.update(float(v) for v in values)
                    label_values = display_values(values)
                    label_counts = "; ".join(
                        f"{v:g}: {int(count):,}" for v, count in zip(values, counts)
                    )
                    if len(values) == 1:
                        notes.append("Mask contains only one label")
                    if len(values) > 50:
                        notes.append("Mask has >50 different values: check if labels are discrete")
            except Exception as exc:
                notes.append(f"ERROR reading pair: {exc}")

        status = "OK" if not notes else "CHECK"
        if not src_path or not mask_path:
            status = "MISSING"
        report.append({
            "case": case, "status": status,
            "MRI": str(src_path or ""), "mask": str(mask_path or ""),
            "MRI_shape": shape, "voxel_spacing_mm": spacing,
            "mask_labels": label_values, "label_voxel_counts": label_counts,
            "notes": " | ".join(notes),
        })
        print(f"{case:20} {status:7}  {shape:18}  spacing={spacing}"
              + (f"  [{'; '.join(notes)}]" if notes else ""))

    write_csv(
        "dataset_report.csv",
        ["case", "status", "MRI", "mask", "MRI_shape", "voxel_spacing_mm",
         "mask_labels", "label_voxel_counts", "notes"], report,
    )
    write_csv(
        "duplicate_files.csv",
        ["case", "type", "selected", "other_copy", "comparison"], duplicates,
    )

    statuses = Counter(row["status"] for row in report)
    print("\n--- SUMMARY ---")
    print(f"Unique cases found: {len(report)}")
    print(f"Paired and OK: {statuses['OK']}")
    print(f"Need checking: {statuses['CHECK']}")
    print(f"Missing image or mask: {statuses['MISSING']}")
    print(f"Extra copies inspected: {len(duplicates)}")
    print(f"All mask values observed: {display_values(sorted(all_labels))}")
    print("Voxel spacings and number of cases:")
    for spacing, count in spacings.most_common():
        print(f"  {spacing} mm: {count} case(s)")
    print("\nSaved: dataset_report.csv and duplicate_files.csv")
    print("Files were only read; your MRI and mask files were not modified.")


if __name__ == "__main__":
    main()
