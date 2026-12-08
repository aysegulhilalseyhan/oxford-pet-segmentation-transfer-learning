"""Measure how the pre-existing test scores change after integrity exclusions.

This is a post-hoc sensitivity analysis only. It does not select a model or
replace the primary official-test results.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from petseg.config import load_config


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--output", type=Path, default=None)
args = parser.parse_args()
cfg = load_config(args.config)
root = Path(cfg["data"]["root"])
out_dir = Path(cfg["project"]["output_dir"])
manifest = pd.read_csv(out_dir / "split_manifest.csv")
test_ids = set(manifest.loc[manifest.split == "test", "image_id"].astype(str))
candidates = pd.read_csv(out_dir / "near_duplicate_candidates.csv")

near_duplicate_test_ids = set()
for row in candidates[candidates["cross_split"]].itertuples(index=False):
    for image_id, split in ((str(row.image_id_1), str(row.split_1)), (str(row.image_id_2), str(row.split_2))):
        if split == "test":
            near_duplicate_test_ids.add(image_id)

degenerate_test_ids = set()
for image_id in test_ids:
    mask = root / "annotations" / "trimaps" / f"{image_id}.png"
    values = np.unique(np.asarray(Image.open(mask)))
    if 1 not in values or 2 not in values:
        degenerate_test_ids.add(image_id)

excluded = near_duplicate_test_ids | degenerate_test_ids
rows = []
for model_name in ("random", "imagenet"):
    for seed in cfg["training"]["seeds"]:
        per_image_path = out_dir / "test_predictions" / f"{model_name}_seed{seed}_per_image.csv"
        frame = pd.read_csv(per_image_path)
        clean = frame[~frame.image_id.astype(str).isin(excluded)]
        rows.append({"config": model_name, "seed": seed, "remaining_test_images": len(clean),
                     "macro_image_mIoU": float(clean.mIoU.mean())})

per_run = pd.DataFrame(rows)
summary = per_run.groupby("config").agg(
    remaining_test_images=("remaining_test_images", "first"),
    macro_image_mIoU_mean=("macro_image_mIoU", "mean"),
    macro_image_mIoU_sd=("macro_image_mIoU", "std"),
).reset_index()
delta = float(summary.set_index("config").loc["imagenet", "macro_image_mIoU_mean"] -
              summary.set_index("config").loc["random", "macro_image_mIoU_mean"])
result = {
    "analysis": "Post-hoc sensitivity on existing saved test predictions; no checkpoint or threshold was changed.",
    "not_primary_result": True,
    "official_test_images": len(test_ids),
    "candidate_test_images_excluded": len(near_duplicate_test_ids),
    "single_class_or_missing_foreground_test_masks_excluded": len(degenerate_test_ids),
    "excluded_test_images_union": len(excluded),
    "remaining_test_images": len(test_ids - excluded),
    "excluded_test_ids": sorted(excluded),
    "per_run": per_run.to_dict(orient="records"),
    "summary": summary.to_dict(orient="records"),
    "imagenet_minus_random_macro_image_mIoU": delta,
}
output = args.output or (out_dir / "integrity_sensitivity.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2), encoding="utf-8")
per_run.to_csv(output.with_name("integrity_sensitivity_by_run.csv"), index=False)
summary.to_csv(output.with_name("integrity_sensitivity_summary.csv"), index=False)
print(json.dumps({k: v for k, v in result.items() if k not in {"excluded_test_ids", "per_run", "summary"}}, indent=2))
print(summary.to_string(index=False))
print(f"Saved post-hoc sensitivity analysis: {output}")
