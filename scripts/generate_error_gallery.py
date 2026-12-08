"""Visualize the lowest-IoU held-out test examples for an evaluated run."""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image
from torchvision.transforms import functional as TF, InterpolationMode

from petseg.config import load_config


parser = argparse.ArgumentParser(description="Create a worst-case test-set segmentation gallery")
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--model", choices=["random", "imagenet"], default="imagenet")
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--count", type=int, default=12)
parser.add_argument("--exclude-integrity-flags", action="store_true",
                    help="Skip test images with degenerate trimaps or reviewed cross-split near-duplicate candidates")
args = parser.parse_args()
if args.count < 1:
    parser.error("--count must be at least 1")

cfg = load_config(args.config)
output = cfg["project"]["output_dir"]
run_name = f"{args.model}_seed{args.seed}"
prediction_path = output / "test_predictions" / f"{run_name}.npz"
metrics_path = output / "test_predictions" / f"{run_name}_per_image.csv"
if not prediction_path.is_file() or not metrics_path.is_file():
    raise FileNotFoundError("Run scripts/evaluate_test.py before generating the test error gallery.")

saved = np.load(prediction_path)
saved_ids = saved["image_ids"].astype(str).tolist()
predictions = saved["predictions"]
metrics = pd.read_csv(metrics_path)
if len(saved_ids) != len(predictions) or set(saved_ids) != set(metrics["image_id"].astype(str)):
    raise ValueError("Saved predictions and per-image test metrics do not contain the same IDs")
prediction_by_id = dict(zip(saved_ids, predictions))
eligible = metrics.copy()
excluded_ids = set()
if args.exclude_integrity_flags:
    audit_path = output / "dataset_audit.json"
    candidate_path = output / "near_duplicate_candidates.csv"
    if not audit_path.is_file() or not candidate_path.is_file():
        raise FileNotFoundError("Integrity-filtered gallery needs dataset_audit.json and near_duplicate_candidates.csv")
    import json
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    excluded_ids.update(audit.get("masks_missing_pet_id1_ids", []))
    excluded_ids.update(audit.get("masks_missing_background_id2_ids", []))
    candidates = pd.read_csv(candidate_path)
    for candidate in candidates[candidates["cross_split"]].itertuples(index=False):
        for candidate_id, split in ((str(candidate.image_id_1), str(candidate.split_1)),
                                     (str(candidate.image_id_2), str(candidate.split_2))):
            if split == "test":
                excluded_ids.add(candidate_id)
    eligible = eligible[~eligible.image_id.astype(str).isin(excluded_ids)]
if eligible.empty:
    raise RuntimeError("No eligible test examples remain after requested exclusions")
worst = eligible.sort_values(["mIoU", "image_id"]).head(min(args.count, len(eligible)))
root = cfg["data"]["root"]
size = cfg["data"]["image_size"]
fig, axes = plt.subplots(len(worst), 4, figsize=(12, 2.75 * len(worst)), squeeze=False)

for row, record in enumerate(worst.itertuples(index=False)):
    image_id = str(record.image_id)
    image = Image.open(root / "images" / f"{image_id}.jpg").convert("RGB")
    image = TF.resize(image, [size, size], interpolation=InterpolationMode.BILINEAR)
    mask = Image.open(root / "annotations" / "trimaps" / f"{image_id}.png")
    mask = TF.resize(mask, [size, size], interpolation=InterpolationMode.NEAREST)
    rgb = np.asarray(image)
    raw = np.asarray(mask)
    truth = raw == 1
    valid = raw != 3
    pred = prediction_by_id[image_id].astype(bool)

    # Correct pixels are transparent; error types are color-coded on the input.
    overlay = rgb.astype(np.float32).copy()
    true_positive = truth & pred & valid
    false_positive = ~truth & pred & valid
    false_negative = truth & ~pred & valid
    ignored = ~valid
    overlay[true_positive] = 0.45 * overlay[true_positive] + 0.55 * np.array([46, 160, 110])
    overlay[false_positive] = 0.45 * overlay[false_positive] + 0.55 * np.array([225, 74, 74])
    overlay[false_negative] = 0.45 * overlay[false_negative] + 0.55 * np.array([70, 130, 220])
    overlay[ignored] = 0.45 * overlay[ignored] + 0.55 * np.array([242, 177, 52])
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    axes[row, 0].imshow(rgb)
    axes[row, 0].set_title(f"{image_id}\nTest mIoU {record.mIoU:.3f}", fontsize=9)
    axes[row, 1].imshow(truth, cmap="Greens", vmin=0, vmax=1)
    axes[row, 1].set_title("Ground-truth pet", fontsize=9)
    axes[row, 2].imshow(pred, cmap="Greens", vmin=0, vmax=1)
    axes[row, 2].set_title("Predicted pet", fontsize=9)
    axes[row, 3].imshow(overlay)
    axes[row, 3].set_title("Error overlay", fontsize=9)
    for axis in axes[row]:
        axis.axis("off")

fig.legend(handles=[
    Patch(facecolor="#2ea06e", label="True positive"),
    Patch(facecolor="#e14a4a", label="False positive"),
    Patch(facecolor="#4682dc", label="False negative"),
    Patch(facecolor="#f2b134", label="Ignored trimap boundary"),
], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.006))
fig.suptitle(f"Lowest-IoU held-out test examples: {run_name}", fontsize=14, y=0.998)
fig.tight_layout(rect=(0, 0.025, 1, 0.985), h_pad=0.7)
gallery_dir = output / "figures"
gallery_dir.mkdir(parents=True, exist_ok=True)
suffix = "_integrity_filtered" if args.exclude_integrity_flags else ""
gallery_path = gallery_dir / f"error_gallery_{run_name}{suffix}.png"
fig.savefig(gallery_path, dpi=180, facecolor="white")
plt.close(fig)
print(f"Saved worst-case test gallery: {gallery_path}")
if args.exclude_integrity_flags:
    print(f"Excluded integrity-flagged IDs: {len(excluded_ids & set(metrics.image_id.astype(str)))}; eligible test images: {len(eligible)}")
