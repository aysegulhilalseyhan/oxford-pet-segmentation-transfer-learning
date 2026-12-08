"""Quantify pixel and trimap-adjacent errors from saved held-out predictions.

This post-hoc analysis does not train or modify models. Per-image rates are
computed on the same 224x224 nearest-neighbour trimaps and ignored ID-3 pixels
used by the official evaluation. The boundary neighbourhood is defined as
valid pixels within 5 pixels of the resized ID-3 trimap region.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", type=Path, default=Path("runs/error_analysis"))
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config_text = config_path.read_text(encoding="utf-8")
    data_match = re.search(r"(?ms)^data:\s*\n(?:(?!^\S).)*?^\s+root:\s*['\"]?([^\n'\"]+)", config_text)
    size_match = re.search(r"(?ms)^data:\s*\n(?:(?!^\S).)*?^\s+image_size:\s*(\d+)", config_text)
    output_match = re.search(r"(?ms)^project:\s*\n(?:(?!^\S).)*?^\s+output_dir:\s*['\"]?([^\n'\"]+)", config_text)
    seed_match = re.search(r"(?m)^\s+seeds:\s*\[([^]]+)\]", config_text)
    if not all((data_match, size_match, output_match, seed_match)):
        raise ValueError(f"Could not read dataset, image size, output, and seeds from {config_path}")
    data_root = Path(data_match.group(1).strip()).expanduser()
    run_root = Path(output_match.group(1).strip()).expanduser()
    if not data_root.is_absolute():
        data_root = (config_path.parent.parent / data_root).resolve()
    if not run_root.is_absolute():
        run_root = (config_path.parent.parent / run_root).resolve()
    image_size = int(size_match.group(1))
    seeds = [int(value.strip()) for value in seed_match.group(1).split(",")]
    test_ids = [line.strip().split()[0] for line in (data_root / "annotations" / "test.txt").read_text(encoding="utf-8").splitlines() if line.strip() and not line.lstrip().startswith("#")]
    target_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]] = {}

    def target_for(image_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]:
        if image_id not in target_cache:
            path = data_root / "annotations" / "trimaps" / f"{image_id}.png"
            with Image.open(path) as mask:
                raw = np.asarray(mask.resize((image_size, image_size), Image.Resampling.NEAREST), dtype=np.uint8)
            pet = raw == 1
            background = raw == 2
            valid = raw != 3
            trimap_band = Image.fromarray((raw == 3).astype(np.uint8) * 255)
            band = np.asarray(trimap_band.filter(ImageFilter.MaxFilter(11))) > 0
            target_cache[image_id] = (pet, background, valid, bool(pet.any() and background.any()), band)
        return target_cache[image_id]

    rows: list[dict[str, object]] = []
    for config in ("random", "imagenet", "imagenet_frozen"):
        for seed in seeds:
            pred_path = run_root / "test_predictions" / f"{config}_seed{seed}.npz"
            if not pred_path.is_file():
                raise FileNotFoundError(f"Missing saved test predictions: {pred_path}")
            with np.load(pred_path) as stored:
                ids = stored["image_ids"].astype(str).tolist()
                predictions = stored["predictions"]
            if ids != test_ids:
                raise ValueError(f"Test ID order differs from official list in {pred_path.name}")
            metric_path = run_root / "test_predictions" / f"{config}_seed{seed}_per_image.csv"
            per_image = pd.read_csv(metric_path).set_index("image_id")

            for image_id, pred_array in zip(ids, predictions):
                pet, background, valid, scorable, band = target_for(image_id)
                if not scorable:
                    continue
                pred = pred_array.astype(bool)
                fp = pred & background
                fn = (~pred) & pet
                valid_band = band & valid
                valid_interior = valid & ~band
                error = fp | fn
                rows.append({
                    "config": config,
                    "seed": int(seed),
                    "image_id": image_id,
                    "macro_image_mIoU": float(per_image.loc[image_id, "mIoU"]),
                    "ground_truth_pet_fraction": float(pet.sum() / valid.sum()),
                    "predicted_pet_fraction": float((pred & valid).sum() / valid.sum()),
                    "false_positive_rate_background": float(fp.sum() / background.sum()),
                    "false_negative_rate_pet": float(fn.sum() / pet.sum()),
                    "trimap_band_error_rate": float(error[valid_band].sum() / max(1, valid_band.sum())),
                    "interior_error_rate": float(error[valid_interior].sum() / max(1, valid_interior.sum())),
                    "fp_pixels": int(fp.sum()),
                    "fn_pixels": int(fn.sum()),
                    "valid_pixels": int(valid.sum()),
                    "trimap_band_valid_pixels": int(valid_band.sum()),
                })

    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "per_image_error_types.csv", index=False)
    metric_cols = ["false_positive_rate_background", "false_negative_rate_pet", "trimap_band_error_rate", "interior_error_rate"]
    per_run = frame.groupby(["config", "seed"], as_index=False).agg(
        n_images=("image_id", "nunique"),
        **{name: (name, "mean") for name in metric_cols},
    )
    per_run.to_csv(args.output / "summary_by_run.csv", index=False)
    summaries = []
    for config, group in per_run.groupby("config", sort=False):
        item: dict[str, object] = {"config": config, "n_seeds": int(group.seed.nunique()), "n_images_per_seed": int(group.n_images.min())}
        for name in metric_cols:
            item[f"{name}_mean"] = float(group[name].mean())
            item[f"{name}_seed_sd"] = float(group[name].std(ddof=1))
        summaries.append(item)
    pd.DataFrame(summaries).to_csv(args.output / "summary_by_configuration.csv", index=False)

    audit_path = run_root / "dataset_audit.json"
    candidates_path = run_root / "near_duplicate_candidates.csv"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    excluded = set(audit.get("masks_missing_pet_id1_ids", [])) | set(audit.get("masks_missing_background_id2_ids", []))
    candidates = pd.read_csv(candidates_path)
    for row in candidates[candidates["cross_split"].astype(bool)].itertuples(index=False):
        if str(row.split_1) == "test":
            excluded.add(str(row.image_id_1))
        if str(row.split_2) == "test":
            excluded.add(str(row.image_id_2))

    image_net11 = frame[(frame.config == "imagenet") & (frame.seed == seeds[0])].copy()
    image_net11["error_type"] = np.select(
        [image_net11.fp_pixels > 1.25 * image_net11.fn_pixels,
         image_net11.fn_pixels > 1.25 * image_net11.fp_pixels],
        ["FP-dominant", "FN-dominant"], default="mixed FP/FN")
    eligible = image_net11[~image_net11.image_id.isin(excluded)]
    selected = eligible.sort_values(["macro_image_mIoU", "image_id"]).head(8)
    selected.to_csv(args.output / "selected_failure_cases.csv", index=False)

    print(f"Scorable images per run: {int(per_run.n_images.min())}; flagged IDs excluded from case table: {len(excluded & set(test_ids))}")
    print("\nMEAN ± seed SD across configurations")
    show = pd.DataFrame(summaries)
    rate_cols = [name for name in show.columns if name.endswith("_mean") or name.endswith("_seed_sd")]
    for column in rate_cols:
        show[column] = show[column].map(lambda value: f"{100*value:.3f}%")
    print(show.to_string(index=False))
    print("\nLOWEST-IOU INTEGRITY-FILTERED IMAGENET SEED 11 CASES")
    display = selected[["image_id", "macro_image_mIoU", "ground_truth_pet_fraction", "predicted_pet_fraction", "false_positive_rate_background", "false_negative_rate_pet", "trimap_band_error_rate", "error_type"]].copy()
    for column in ("ground_truth_pet_fraction", "predicted_pet_fraction", "false_positive_rate_background", "false_negative_rate_pet", "trimap_band_error_rate"):
        display[column] = display[column].map(lambda value: f"{100*value:.2f}%")
    display["macro_image_mIoU"] = display["macro_image_mIoU"].map(lambda value: f"{value:.4f}")
    print(display.to_string(index=False))


if __name__ == "__main__":
    main()
