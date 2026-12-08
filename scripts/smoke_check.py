"""Run a fast end-to-end check without starting model training."""
import argparse
import math

import torch

from petseg.config import load_config, select_device
from petseg.data import PetSegmentationDataset, create_or_load_split
from petseg.losses import masked_bce_dice_loss
from petseg.metrics import confusion_matrix_binary, metrics_from_confusion
from petseg.model import ResNet18UNet


parser = argparse.ArgumentParser(description="Check data, masks, model, loss, and metrics on a few examples")
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--samples", type=int, default=2)
args = parser.parse_args()
if args.samples < 1:
    parser.error("--samples must be at least 1")

cfg = load_config(args.config)
device = select_device()
output = cfg["project"]["output_dir"]
train_ids, val_ids, test_ids = create_or_load_split(
    cfg["data"]["root"], output / "split_manifest.csv",
    cfg["data"]["validation_fraction"], cfg["data"]["split_seed"],
)
count = min(args.samples, len(train_ids))
dataset = PetSegmentationDataset(
    cfg["data"]["root"], train_ids[:count], cfg["data"]["image_size"],
    augment=False, ignore_index=cfg["data"]["ignore_index"],
)
images, targets, image_ids = zip(*(dataset[i] for i in range(count)))
images = torch.stack(images).to(device)
targets = torch.stack(targets).to(device)
valid_values = set(torch.unique(targets).detach().cpu().tolist())
allowed = {0, 1, cfg["data"]["ignore_index"]}
if not valid_values.issubset(allowed):
    raise ValueError(f"Unexpected processed target values: {sorted(valid_values)}")

model = ResNet18UNet(pretrained=False).to(device).eval()
with torch.no_grad():
    logits = model(images)
loss = masked_bce_dice_loss(logits, targets, cfg["data"]["ignore_index"])
if not torch.isfinite(logits).all() or not math.isfinite(float(loss)):
    raise ValueError("Model produced non-finite logits or loss")
prediction = (logits[:, 0] >= 0).long()
cm = confusion_matrix_binary(prediction[0], targets[0], cfg["data"]["ignore_index"])
metric_values = metrics_from_confusion(cm)
if not all(math.isfinite(value) for value in metric_values.values()):
    raise ValueError("Metric calculation produced a non-finite value")

print("Pipeline smoke check passed.")
print(f"Device: {device}; sample IDs: {', '.join(image_ids)}")
print(f"Split sizes: train={len(train_ids)}, validation={len(val_ids)}, test={len(test_ids)}")
print(f"Image batch: {tuple(images.shape)}; target batch: {tuple(targets.shape)}; logits: {tuple(logits.shape)}")
print(f"Observed target values: {sorted(valid_values)}; loss: {float(loss):.4f}; sample mIoU: {metric_values['mIoU']:.4f}")
print("This check does not train or change any model checkpoint.")
