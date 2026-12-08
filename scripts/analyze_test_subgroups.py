"""Post-hoc, label-defined subgroup analysis of saved held-out predictions.

This script does not train models or change the primary test result. Subgroups
are defined from the official test masks/species metadata, independently of
the prediction scores. It excludes only masks with no valid pet/background
labels because pet-boundary quality cannot be scored for those cases.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from petseg.config import load_config
from petseg.data import official_lists


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--output", type=Path, default=Path("runs/subgroup_analysis"))
args = parser.parse_args()

cfg = load_config(args.config)
root = Path(cfg["data"]["root"])
run_root = Path(cfg["project"]["output_dir"])
_, _, official_test_ids = official_lists(root)
manifest = pd.read_csv(run_root / "split_manifest.csv")
test_ids = manifest.loc[manifest.split == "test", "image_id"].astype(str).tolist()
if set(test_ids) != set(official_test_ids):
    raise ValueError("Saved test split differs from the official test IDs")

rows = []
for image_id in test_ids:
    mask_path = root / "annotations" / "trimaps" / f"{image_id}.png"
    with Image.open(mask_path) as image:
        mask = np.asarray(image, dtype=np.uint8)
    pet = mask == 1
    background = mask == 2
    valid_count = int(pet.sum() + background.sum())
    rows.append({
        "image_id": image_id,
        "species": "cat" if image_id.rsplit("_", 1)[0][0].isupper() else "dog",
        "breed": image_id.rsplit("_", 1)[0],
        "valid_mask": bool(pet.any() and background.any()),
        "pet_fraction": float(pet.sum() / valid_count) if valid_count else np.nan,
        "boundary_fraction": float((mask == 3).mean()),
    })
meta = pd.DataFrame(rows)
valid = meta[meta.valid_mask].copy()
valid["pet_area_group"] = pd.qcut(
    valid.pet_fraction.rank(method="first"), q=3,
    labels=["small_pet_area", "medium_pet_area", "large_pet_area"],
)
valid["boundary_group"] = pd.qcut(
    valid.boundary_fraction.rank(method="first"), q=3,
    labels=["low_boundary_fraction", "medium_boundary_fraction", "high_boundary_fraction"],
)

per_run = []
for config in ("random", "imagenet"):
    for seed in cfg["training"]["seeds"]:
        path = run_root / "test_predictions" / f"{config}_seed{seed}_per_image.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing saved test metrics: {path}")
        frame = pd.read_csv(path)
        if set(frame.image_id.astype(str)) != set(test_ids):
            raise ValueError(f"Test prediction IDs differ for {config} seed {seed}")
        frame["config"] = config
        frame["seed"] = seed
        per_run.append(frame)
scores = pd.concat(per_run, ignore_index=True)
scores = scores.merge(valid, on="image_id", how="inner", validate="many_to_one")

group_columns = ["species", "pet_area_group", "boundary_group"]
result_rows = []
for group_col in group_columns:
    for category, group in valid.groupby(group_col, observed=True):
        ids = set(group.image_id)
        local = scores[scores.image_id.isin(ids)]
        seed_means = local.groupby(["config", "seed"])[["mIoU", "pet_Dice"]].mean().reset_index()
        row = {"group": group_col, "category": str(category), "n_images": len(ids)}
        for config in ("random", "imagenet"):
            c = seed_means[seed_means.config == config]
            row[f"{config}_mIoU_mean"] = float(c.mIoU.mean())
            row[f"{config}_mIoU_seed_sd"] = float(c.mIoU.std(ddof=1))
            row[f"{config}_pet_Dice_mean"] = float(c.pet_Dice.mean())
            row[f"{config}_pet_Dice_seed_sd"] = float(c.pet_Dice.std(ddof=1))
        row["imagenet_minus_random_mIoU"] = row["imagenet_mIoU_mean"] - row["random_mIoU_mean"]
        paired = seed_means.pivot(index="seed", columns="config", values="mIoU")
        row["paired_delta_seed_sd"] = float((paired.imagenet - paired.random).std(ddof=1))
        result_rows.append(row)

args.output.mkdir(parents=True, exist_ok=True)
meta.to_csv(args.output / "test_mask_metadata.csv", index=False)
result = pd.DataFrame(result_rows)
result.to_csv(args.output / "test_subgroup_metrics.csv", index=False)
excluded = sorted(meta.loc[~meta.valid_mask, "image_id"].tolist())
(args.output / "analysis_notes.txt").write_text(
    "Post-hoc subgroup analysis of the fixed official test set.\n"
    f"Official test images: {len(meta)}; scorable images: {len(valid)}; "
    f"source masks with no pet or no background pixels excluded from subgroup summaries: {len(excluded)}.\n"
    "Pet-area and boundary-fraction tertiles were derived from ground-truth trimaps, not model scores.\n"
    "For each subgroup, metrics are averaged per image within each seed, then summarized as mean and SD across three seeds.\n"
    "These are descriptive post-hoc strata on one fixed test split; they do not establish causality or statistical significance.\n"
    "Excluded unscorable IDs: " + ", ".join(excluded) + "\n",
    encoding="utf-8",
)

plot = result[result.group.isin(["species", "pet_area_group", "boundary_group"])].copy()
short_group = {
    "species": "Species",
    "pet_area_group": "Pet area",
    "boundary_group": "Trimap boundary",
}
short_category = {
    "small_pet_area": "small",
    "medium_pet_area": "medium",
    "large_pet_area": "large",
    "low_boundary_fraction": "low",
    "medium_boundary_fraction": "medium",
    "high_boundary_fraction": "high",
    "cat": "cat",
    "dog": "dog",
}
plot["label"] = plot.group.map(short_group) + ": " + plot.category.map(short_category)
plot = plot.sort_values(["group", "category"])
fig, ax = plt.subplots(figsize=(9.0, max(4.8, 0.39 * len(plot))))
y = np.arange(len(plot))
ax.axvline(0, color="#334155", linewidth=1)
ax.errorbar(plot.imagenet_minus_random_mIoU, y,
            xerr=plot["paired_delta_seed_sd"],
            fmt="o", color="#2563A6", ecolor="#7C9DBA", capsize=3, markersize=5)
ax.set_yticks(y, plot.label)
ax.set_xlabel("ImageNet minus random initialization (macro-image mIoU)")
ax.set_title("Held-out test subgroup comparison across three seeds")
ax.grid(axis="x", alpha=0.22)
fig.tight_layout()
fig.savefig(args.output / "test_subgroup_miou_difference.png", dpi=220, bbox_inches="tight")
plt.close(fig)

print(f"Saved subgroup analysis for {len(valid)}/{len(meta)} scorable official test images to {args.output}")
print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
