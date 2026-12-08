import argparse
import pandas as pd
from petseg.config import load_config,select_device
from petseg.data import create_or_load_split
from petseg.evaluation import evaluate_all_runs

parser=argparse.ArgumentParser(description="Evaluate best validation checkpoints on held-out test set")
parser.add_argument("--config",default="configs/default.yaml")
parser.add_argument("--only",default=None,help="Evaluate one configuration from the selected YAML file and merge it into existing result tables")
parser.add_argument("--device",choices=["auto","cuda","mps","cpu"],default="auto")
args=parser.parse_args()
cfg=load_config(args.config); device=select_device(args.device)
if args.only is not None and args.only not in cfg["experiments"]:
    parser.error(f"Unknown configuration {args.only!r}; choose from: {', '.join(cfg['experiments'])}")
root=cfg["data"]["root"]; output=cfg["project"]["output_dir"]
_,_,test=create_or_load_split(root,output/"split_manifest.csv",cfg["data"]["validation_fraction"],cfg["data"]["split_seed"])
selected=[args.only] if args.only else list(cfg["experiments"])
missing=[str(output/f"{name}_seed{seed}"/"best.pt") for name in selected for seed in cfg["training"]["seeds"] if not (output/f"{name}_seed{seed}"/"best.pt").exists()]
if missing: raise RuntimeError("Train the selected configurations before test evaluation. Missing checkpoints: "+", ".join(missing))
per_run,_,_,_,pooled=evaluate_all_runs(cfg,test,device,selected)
metrics_path=output/"test_metrics_by_run.csv"
if args.only and metrics_path.is_file():
    existing=pd.read_csv(metrics_path)
    existing=existing[~existing.config.isin(selected)]
    per_run=pd.concat([existing,per_run],ignore_index=True)
    per_run=per_run.sort_values(["config","seed"]).reset_index(drop=True)
per_run.to_csv(metrics_path,index=False)
summary=per_run.groupby("config").agg(
    test_mIoU_mean=("macro_image_mIoU","mean"),test_mIoU_std=("macro_image_mIoU","std"),
    pet_Dice_mean=("pet_Dice","mean"),pet_Dice_std=("pet_Dice","std"),
    pet_precision_mean=("pet_precision","mean"),pet_recall_mean=("pet_recall","mean"),
    pet_IoU_mean=("pet_IoU","mean")).reset_index()
summary.to_csv(output/"test_summary.csv",index=False)
print("Per-run test metrics:")
print(per_run.to_string(index=False))
print("\nMean and standard deviation across seeds:")
print(summary.to_string(index=False))
summary_by_config=summary.set_index("config")
if {"imagenet","random"}.issubset(summary_by_config.index):
    delta=summary_by_config.loc["imagenet","test_mIoU_mean"]-summary_by_config.loc["random","test_mIoU_mean"]
    print(f"\nImageNet minus random mIoU: {delta:.4f}; proposal target >=0.03: {delta>=0.03}")
if "imagenet_frozen" in summary_by_config.index:
    frozen=summary_by_config.loc["imagenet_frozen","test_mIoU_mean"]
    print(f"ImageNet frozen encoder mean test mIoU: {frozen:.4f}")
if args.only is None or args.only == "imagenet":
    print(f"Reference confusion matrix for ImageNet seed {cfg['training']['seeds'][0]} (true rows background/pet; predicted columns background/pet):")
    print(pooled)
