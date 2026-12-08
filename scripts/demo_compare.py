"""Compare the saved random and ImageNet checkpoints on one pet image."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF, InterpolationMode

from petseg.config import load_config, select_device
from petseg.model import ResNet18UNet


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--image", required=True, type=Path)
parser.add_argument("--mask", type=Path, default=None, help="Optional official trimap for per-image metrics")
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
parser.add_argument("--output", type=Path, default=Path("runs/demo_output/model_comparison.png"))
args = parser.parse_args()
if not args.image.is_file():
    parser.error(f"Image not found: {args.image}")
if args.mask is not None and not args.mask.is_file():
    parser.error(f"Mask not found: {args.mask}")

cfg = load_config(args.config)
device = select_device(args.device)
size = int(cfg["data"]["image_size"])
threshold = float(cfg["inference"]["threshold"])
image = Image.open(args.image).convert("RGB")
original = np.asarray(image)
resized = TF.resize(image, [size, size], interpolation=InterpolationMode.BILINEAR)
x = TF.to_tensor(resized)
x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0).to(device)

predictions = {}
probabilities = {}
for name in ("random", "imagenet"):
    checkpoint_path = Path(cfg["project"]["output_dir"]) / f"{name}_seed{args.seed}" / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Saved checkpoint is missing: {checkpoint_path}")
    model = ResNet18UNet(pretrained=False).to(device).eval()
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    with torch.inference_mode():
        prob = torch.sigmoid(model(x)[0, 0]).cpu().numpy()
    predictions[name] = prob >= threshold
    probabilities[name] = prob
    del model

def restore(binary: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(binary.astype(np.uint8) * 255).resize(image.size, Image.Resampling.NEAREST)) > 0

def overlay(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = original.astype(np.float32).copy()
    c = np.asarray(color, dtype=np.float32)
    out[mask] = 0.50 * out[mask] + 0.50 * c
    return np.clip(out, 0, 255).astype(np.uint8)

random_mask = restore(predictions["random"])
imagenet_mask = restore(predictions["imagenet"])
has_gt = args.mask is not None
panels = 6 if has_gt else 5
fig, axes = plt.subplots(1, panels, figsize=(4.0 * panels, 4.6))
if panels == 1:
    axes = [axes]
axes[0].imshow(original); axes[0].set_title("Input image")
offset = 1
if has_gt:
    raw = Image.open(args.mask)
    raw = TF.resize(raw, [size, size], interpolation=InterpolationMode.NEAREST)
    raw = np.asarray(raw, dtype=np.uint8)
    gt = raw == 1
    valid = (raw == 1) | (raw == 2)
    axes[1].imshow(gt, cmap="gray", vmin=0, vmax=1); axes[1].set_title("Ground-truth pet")
    offset = 2
    for name, pred in (("random", predictions["random"]), ("imagenet", predictions["imagenet"])):
        gt_small = gt
        intersection = int((pred & gt_small & valid).sum())
        pred_count = int((pred & valid).sum())
        gt_count = int((gt_small & valid).sum())
        union = pred_count + gt_count - intersection
        iou = intersection / union if union else 1.0
        dice = (2 * intersection) / (pred_count + gt_count) if (pred_count + gt_count) else 1.0
        if name == "random":
            random_scores = (iou, dice)
        else:
            imagenet_scores = (iou, dice)
    titles = [f"Random\nIoU {random_scores[0]:.3f} | Dice {random_scores[1]:.3f}",
              f"ImageNet fine-tuned\nIoU {imagenet_scores[0]:.3f} | Dice {imagenet_scores[1]:.3f}"]
else:
    titles = ["Random initialization", "ImageNet fine-tuned"]
axes[offset].imshow(random_mask, cmap="gray", vmin=0, vmax=1); axes[offset].set_title(titles[0])
axes[offset + 1].imshow(imagenet_mask, cmap="gray", vmin=0, vmax=1); axes[offset + 1].set_title(titles[1])
axes[offset + 2].imshow(overlay(random_mask, (245, 158, 11))); axes[offset + 2].set_title("Random overlay")
axes[offset + 3].imshow(overlay(imagenet_mask, (20, 160, 110))); axes[offset + 3].set_title("ImageNet overlay")
for ax in axes:
    ax.axis("off")
fig.suptitle(f"ResNet18 U-Net-style comparison | seed {args.seed} | threshold {threshold:.2f} | {device}")
fig.tight_layout()
args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=190, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved side-by-side demo: {args.output}")
print(f"Models: random and ImageNet fine-tuned, seed {args.seed}; device: {device}; input: {image.width}x{image.height} -> {size}x{size}")
if has_gt:
    print(f"Trimap ID 3 ignored; random IoU/Dice={random_scores[0]:.4f}/{random_scores[1]:.4f}; ImageNet IoU/Dice={imagenet_scores[0]:.4f}/{imagenet_scores[1]:.4f}")
