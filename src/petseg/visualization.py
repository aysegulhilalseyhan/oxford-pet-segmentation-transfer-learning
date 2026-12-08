from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from PIL import Image
from torchvision.transforms import functional as TF, InterpolationMode


PET_COLOR = np.array([46, 160, 110], dtype=np.float32)
BOUNDARY_COLOR = np.array([242, 177, 52], dtype=np.float32)


def architecture_figure(output_path: Path):
    """Save a padded U-shaped encoder/decoder diagram with explicit skip arrows."""
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("ResNet18 U-Net-style segmentation architecture", fontsize=17, weight="bold", pad=20)

    def add_box(x, y, width, label, facecolor):
        height = 0.095
        patch = FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0.012,rounding_size=0.012",
            facecolor=facecolor, edgecolor="#315b7d", linewidth=1.5, zorder=3,
        )
        ax.add_patch(patch)
        ax.text(x, y, label, ha="center", va="center", fontsize=8.7, zorder=4)
        return (x - width / 2, x + width / 2, y)

    input_node = add_box(0.075, 0.82, 0.12, "Input RGB\n3 x 224 x 224", "#f3f5f7")
    encoder_nodes = [
        add_box(0.225, 0.82, 0.135, "ResNet18 stem\n64 x 112 x 112", "#dceeff"),
        add_box(0.365, 0.67, 0.135, "Layer 1\n64 x 56 x 56", "#dceeff"),
        add_box(0.505, 0.52, 0.135, "Layer 2\n128 x 28 x 28", "#dceeff"),
        add_box(0.645, 0.37, 0.135, "Layer 3\n256 x 14 x 14", "#dceeff"),
        add_box(0.735, 0.16, 0.145, "Layer 4 bottleneck\n512 x 7 x 7", "#c6dcf5"),
    ]
    decoder_nodes = [
        add_box(0.81, 0.37, 0.13, "Decoder 14 x 14\n256 channels", "#e1f3e7"),
        add_box(0.81, 0.52, 0.13, "Decoder 28 x 28\n128 channels", "#e1f3e7"),
        add_box(0.81, 0.67, 0.13, "Decoder 56 x 56\n64 channels", "#e1f3e7"),
        add_box(0.81, 0.82, 0.13, "Decoder 112 x 112\n64 channels", "#e1f3e7"),
    ]
    output_node = add_box(0.94, 0.82, 0.105, "Mask\n1 x 224 x 224", "#fff0d8")

    def arrow(start, end, color="#34536b", linestyle="-", linewidth=1.8, radius=0):
        ax.add_patch(FancyArrowPatch(
            start, end, connectionstyle=f"arc3,rad={radius}", arrowstyle="-|>",
            mutation_scale=13, linewidth=linewidth, linestyle=linestyle,
            color=color, zorder=2,
        ))

    # Encoder path from the image to the bottleneck.
    for source, target in zip([input_node] + encoder_nodes[:-1], encoder_nodes):
        arrow((source[1], source[2]), (target[0], target[2]))
    # Bottleneck flows up through the decoder and returns a full-resolution mask.
    arrow((encoder_nodes[-1][1], encoder_nodes[-1][2]),
          (decoder_nodes[0][0], decoder_nodes[0][2]), radius=-0.08)
    for source, target in zip(decoder_nodes, decoder_nodes[1:]):
        arrow(((source[0] + source[1]) / 2, source[2] + 0.048),
              ((target[0] + target[1]) / 2, target[2] - 0.048))
    arrow((decoder_nodes[-1][1], decoder_nodes[-1][2]),
          (output_node[0], output_node[2]))
    # Matching skip connections: layer3->14, layer2->28, layer1->56, stem->112.
    for source, target in zip(encoder_nodes[3::-1], decoder_nodes):
        arrow((source[1], source[2]), (target[0], target[2]),
              color="#d18a38", linestyle="--", linewidth=1.5)

    ax.text(0.5, 0.96, "Solid arrows: feature flow     Dashed arrows: skip-feature concatenation",
            ha="center", fontsize=10, color="#455a64")
    ax.text(0.5, 0.045, "Each decoder stage upsamples, concatenates the matching encoder map, then applies two 3 x 3 convolutions.",
            ha="center", fontsize=9, color="#455a64")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.86, bottom=0.1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_eda(data_root: Path, all_ids: list[str], output_path: Path):
    """Make a readable horizontal count plot; Oxford breeds are near, but not exactly, 200 each."""
    counts = pd.Series([image_id.rsplit("_", 1)[0] for image_id in all_ids]).value_counts().sort_values()
    mean_count = counts.mean()
    fig, ax = plt.subplots(figsize=(10, 11))
    bars = ax.barh(counts.index, counts.values, color="#4f81bd", height=0.72)
    ax.axvline(mean_count, color="#d18a38", linestyle="--", linewidth=1.6,
               label=f"Mean: {mean_count:.1f}")
    ax.set_xlim(0, max(counts.values) + 18)
    ax.set_xlabel("Official images")
    ax.set_ylabel("Breed")
    ax.set_title(f"Oxford-IIIT Pet: official image count by breed (n={len(all_ids):,})", pad=14)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    for bar, value in zip(bars, counts.values):
        ax.text(value + 1.5, bar.get_y() + bar.get_height() / 2, str(value),
                va="center", ha="left", fontsize=8, color="#334e68")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_overlays(data_root: Path, image_ids: list[str], image_size: int, output_path: Path, n: int = 6):
    """Show original aspect ratios and a class-keyed overlay without resizing or distorting examples."""
    chosen = image_ids[:n]
    if not chosen:
        raise ValueError("No image IDs were supplied for the overlay figure")
    fig, axes = plt.subplots(len(chosen), 3, figsize=(12, 3.25 * len(chosen)), squeeze=False)
    cmap = ListedColormap(["#2ea06e", "#465363", "#f2b134"])
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap.N)
    for row, image_id in enumerate(chosen):
        image = Image.open(data_root / "images" / f"{image_id}.jpg").convert("RGB")
        mask = Image.open(data_root / "annotations" / "trimaps" / f"{image_id}.png")
        if image.size != mask.size:
            raise ValueError(f"Image/trimap dimensions differ for {image_id}: {image.size} vs {mask.size}")
        rgb = np.asarray(image).copy()
        raw = np.asarray(mask)
        overlay = rgb.astype(np.float32)
        pet = raw == 1
        boundary = raw == 3
        overlay[pet] = 0.72 * overlay[pet] + 0.28 * PET_COLOR
        overlay[boundary] = 0.48 * overlay[boundary] + 0.52 * BOUNDARY_COLOR
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
        axes[row, 0].imshow(rgb, interpolation="nearest")
        axes[row, 0].set_title(f"{image_id}  ({image.width} x {image.height})", fontsize=10)
        axes[row, 1].imshow(raw, cmap=cmap, norm=norm, interpolation="nearest")
        axes[row, 1].set_title("Trimap classes", fontsize=10)
        axes[row, 2].imshow(overlay, interpolation="nearest")
        axes[row, 2].set_title("Overlay: pet + uncertain edge", fontsize=10)
        for ax in axes[row]:
            ax.axis("off")
    legend = [
        Patch(facecolor="#2ea06e", label="Pet foreground (ID 1)"),
        Patch(facecolor="#465363", label="Background (ID 2)"),
        Patch(facecolor="#f2b134", label="Uncertain boundary (ID 3; ignored in loss/metrics)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Oxford-IIIT Pet annotation audit (original image proportions)", fontsize=15, y=0.995)
    fig.tight_layout(rect=(0, 0.035, 1, 0.98), h_pad=1.1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_training_curves(output_root: Path, config_names: list[str], seeds: list[int], output_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    found = False
    for name in config_names:
        for seed in seeds:
            path = output_root / f"{name}_seed{seed}" / "history.csv"
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            found = True
            label = f"{name}, seed {seed}"
            axes[0].plot(frame.epoch, frame.train_loss, marker=".", alpha=0.7, label=label)
            axes[1].plot(frame.epoch, frame.val_mIoU, marker=".", alpha=0.7, label=label)
    if not found:
        plt.close(fig)
        raise FileNotFoundError("No run histories found. Train at least one run first.")
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Validation mIoU", xlabel="Epoch", ylabel="mIoU", ylim=(0, 1))
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)
