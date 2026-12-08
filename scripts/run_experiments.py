import argparse
from petseg.config import load_config,select_device
from petseg.data import create_or_load_split
from petseg.engine import run_experiments

parser=argparse.ArgumentParser(description="Run the selected ResNet18 U-Net experiments")
parser.add_argument("--config",default="configs/default.yaml")
parser.add_argument("--only",default=None,help="Optional single configuration name from the selected YAML file")
parser.add_argument("--device",choices=["auto","cuda","mps","cpu"],default="auto")
args=parser.parse_args()
cfg=load_config(args.config); device=select_device(args.device)
if args.only is not None and args.only not in cfg["experiments"]:
    parser.error(f"Unknown configuration {args.only!r}; choose from: {', '.join(cfg['experiments'])}")
root=cfg["data"]["root"]; output=cfg["project"]["output_dir"]
train,val,test=create_or_load_split(root,output/"split_manifest.csv",cfg["data"]["validation_fraction"],cfg["data"]["split_seed"])
print(f"Device: {device}; train={len(train)}, validation={len(val)}, test={len(test)}")
selected=[args.only] if args.only else None
run_experiments(cfg,train,val,test,device,selected)
if (output/"test_summary.csv").is_file():
    print(f"Training runs completed. Existing held-out metrics are in {output/'test_summary.csv'}; they were not recomputed by this command.")
else:
    print("Training runs completed. Held-out test evaluation is still pending; run scripts/evaluate_test.py after all runs finish.")
