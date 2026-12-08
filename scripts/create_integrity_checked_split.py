"""Build a documented split that excludes degenerate labels and dev/test lookalikes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from petseg.config import load_config
from petseg.data import official_lists


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--output-dir", type=Path, default=None)
args = parser.parse_args()
cfg = load_config(args.config)
root = cfg["data"]["root"]
project_root = Path(args.config).resolve().parent.parent
source_output = cfg["project"]["output_dir"]
output_dir = args.output_dir or (project_root / "runs_integrity_checked")
base_manifest_path = source_output / "split_manifest.csv"
candidate_path = source_output / "near_duplicate_candidates.csv"
if not base_manifest_path.is_file() or not candidate_path.is_file():
    parser.error("Create the base split and run scripts/check_near_duplicates.py first.")

all_ids, trainval_ids, test_ids = official_lists(root)
base = pd.read_csv(base_manifest_path).set_index("image_id").split.astype(str).to_dict()
candidates = pd.read_csv(candidate_path)
official = set(all_ids)
if set(base) != official:
    raise ValueError("Base split manifest does not match the official master list")

# The official archive contains masks with no foreground pixels at all. These
# labels cannot supervise a pet/background boundary, so preserve and report them
# while keeping them out of model fitting and metric calculation.
bad_mask_ids = []
for image_id in all_ids:
    mask = np.asarray(Image.open(root / "annotations" / "trimaps" / f"{image_id}.png"))
    if not np.any(mask == 1) or not np.any(mask == 2):
        bad_mask_ids.append(image_id)

# Keep the official test images. Remove the development-side member of every
# manually reviewed pHash candidate pair that crosses into the official test set.
near_duplicate_exclusions = set()
cross_split_pairs = []
for row in candidates[candidates["cross_split"]].itertuples(index=False):
    first, second = str(row.image_id_1), str(row.image_id_2)
    first_split, second_split = str(row.split_1), str(row.split_2)
    if "test" in (first_split, second_split) and first_split != second_split:
        test_id = first if first_split == "test" else second
        development_id = second if test_id == first else first
        if development_id in trainval_ids:
            near_duplicate_exclusions.add(development_id)
        cross_split_pairs.append({"development_id": development_id, "test_id": test_id,
                                  "hamming_distance": int(row.hamming_distance)})

rows = []
for image_id in all_ids:
    original_split = base[image_id]
    if image_id in bad_mask_ids:
        split = "excluded_mask"
    elif image_id in near_duplicate_exclusions:
        split = "excluded_near_duplicate"
    else:
        split = original_split
    rows.append((image_id, split, original_split))

output_dir.mkdir(parents=True, exist_ok=True)
manifest = pd.DataFrame(rows, columns=["image_id", "split", "original_split"])
manifest.to_csv(output_dir / "split_manifest.csv", index=False)

# Ensure the remaining images still respect the official trainval/test boundary.
train = set(manifest.loc[manifest.split == "train", "image_id"])
validation = set(manifest.loc[manifest.split == "validation", "image_id"])
test = set(manifest.loc[manifest.split == "test", "image_id"])
if train & validation or (train | validation) & test:
    raise AssertionError("Integrity-checked split has an overlap")
for pair in cross_split_pairs:
    if pair["development_id"] in train | validation:
        raise AssertionError(f"Near-duplicate development image was not excluded: {pair}")

summary = {
    "description": "Integrity-aware sensitivity split; preserves original train/validation assignments for retained images.",
    "official_trainval": len(trainval_ids),
    "official_test": len(test_ids),
    "train_retained": len(train),
    "validation_retained": len(validation),
    "test_retained": len(test),
    "excluded_single_class_or_missing_foreground_masks": sorted(bad_mask_ids),
    "excluded_development_images_with_test_near_duplicate_candidates": sorted(near_duplicate_exclusions - set(bad_mask_ids)),
    "cross_split_candidate_pairs_reviewed": cross_split_pairs,
    "test_images_are_official_test_ids": test <= set(test_ids),
}
(output_dir / "integrity_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k not in {"excluded_single_class_or_missing_foreground_masks", "excluded_development_images_with_test_near_duplicate_candidates", "cross_split_candidate_pairs_reviewed"}}, indent=2))
print(f"Degenerate official masks excluded: {len(bad_mask_ids)}")
print(f"Development near-duplicate candidates excluded: {len(near_duplicate_exclusions - set(bad_mask_ids))}")
print(f"Manifest: {output_dir / 'split_manifest.csv'}")
