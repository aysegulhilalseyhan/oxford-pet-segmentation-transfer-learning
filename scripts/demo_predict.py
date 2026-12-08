"""Run one checkpoint on a user-supplied image and save an explainable preview."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF, InterpolationMode

from petseg.config import load_config, select_device
from petseg.model import ResNet18UNet


parser = argparse.ArgumentParser(description="Local pet foreground segmentation demo")
parser.add_argument("--image", required=True, type=Path, help="Path to an RGB image")
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--model", default="imagenet", help="Configuration name, for example imagenet, random, or imagenet_frozen")
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
parser.add_argument("--output", type=Path, default=None, help="PNG output path (default: runs/demo_output/<image>_prediction.png)")
args = parser.parse_args()

if not args.image.is_file():
    parser.error(f"Image file not found: {args.image}")

cfg = load_config(args.config)
device = select_device(args.device)
if args.model not in cfg["experiments"]:
    parser.error(f"Unknown configuration {args.model!r}; choose from: {', '.join(cfg['experiments'])}")
checkpoint = cfg["project"]["output_dir"] / f"{args.model}_seed{args.seed}" / "best.pt"
if not checkpoint.is_file():
    parser.error(f"Checkpoint not found: {checkpoint}")

# The checkpoint includes all encoder weights, so inference does not need to download
# the original ImageNet initialization again.
model = ResNet18UNet(pretrained=False).to(device).eval()
state = torch.load(checkpoint, map_location=device, weights_only=False)
model.load_state_dict(state["model"])

original = Image.open(args.image).convert("RGB")
size = cfg["data"]["image_size"]
resized = TF.resize(original, [size, size], interpolation=InterpolationMode.BILINEAR)
x = TF.to_tensor(resized)
x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0).to(device)
with torch.inference_mode():
    probability = torch.sigmoid(model(x)[0, 0]).cpu().numpy()

mask_small = Image.fromarray((probability >= cfg["inference"]["threshold"]).astype(np.uint8) * 255)
mask = np.asarray(mask_small.resize(original.size, Image.Resampling.NEAREST)) > 0
probability_large = np.asarray(Image.fromarray((probability * 255).astype(np.uint8)).resize(original.size, Image.Resampling.BILINEAR)) / 255.0
rgb = np.asarray(original)
overlay = rgb.astype(np.float32).copy()
green = np.array([42, 175, 118], dtype=np.float32)
overlay[mask] = 0.48 * overlay[mask] + 0.52 * green
overlay = np.clip(overlay, 0, 255).astype(np.uint8)

output = args.output or (cfg["project"]["output_dir"] / "demo_output" / f"{args.image.stem}_prediction.png")
output.parent.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
axes[0].imshow(rgb); axes[0].set_title("Input image")
axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1); axes[1].set_title("Predicted pet mask")
axes[2].imshow(overlay); axes[2].set_title("Pet overlay")
heat = axes[3].imshow(probability_large, cmap="viridis", vmin=0, vmax=1)
axes[3].set_title("Pet probability")
fig.colorbar(heat, ax=axes[3], fraction=0.046, pad=0.04)
for axis in axes:
    axis.axis("off")
fig.suptitle(f"ResNet18 U-Net-style demo | {args.model}, seed {args.seed} | {device} | threshold {cfg['inference']['threshold']:.2f}")
fig.tight_layout()
fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)

mask_path = output.with_name(output.stem + "_mask.png")
Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
print(f"Saved inference preview: {output}")
print(f"Saved binary mask: {mask_path}")
print(f"Checkpoint: {checkpoint}")
print(f"Device: {device}; input size: {original.width} x {original.height}; processed size: {size} x {size}")
print("This is a prototype inference example, not a test metric.")
