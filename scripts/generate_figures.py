import argparse
import random

from petseg.config import load_config
from petseg.data import official_lists
from petseg.visualization import architecture_figure,plot_eda,plot_overlays,plot_training_curves

parser=argparse.ArgumentParser(description="Generate project data, architecture, and training figures")
parser.add_argument("--config",default="configs/default.yaml",help="YAML configuration; use checkpoint2.yaml after the frozen ablation")
args=parser.parse_args()
cfg=load_config(args.config); root=cfg["data"]["root"]
all_ids,_,_=official_lists(root); out=cfg["project"]["output_dir"]/"figures"
architecture_figure(out/"model_architecture.png")
plot_eda(root,all_ids,out/"breed_counts.png")
plot_overlays(root,random.Random(2026).sample(all_ids,6),cfg["data"]["image_size"],out/"mask_overlays.png")
try:
    plot_training_curves(cfg["project"]["output_dir"],list(cfg["experiments"]),cfg["training"]["seeds"],out/"training_curves.png")
except FileNotFoundError as exc:
    print(exc)
print("Figures saved in",out)
