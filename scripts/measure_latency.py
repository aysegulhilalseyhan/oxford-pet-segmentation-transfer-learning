import argparse,time
import numpy as np
import torch
from petseg.config import load_config
from petseg.data import create_or_load_split,PetSegmentationDataset
from petseg.model import ResNet18UNet

parser=argparse.ArgumentParser()
parser.add_argument("--config",default="configs/default.yaml")
parser.add_argument("--model",choices=["random","imagenet"],default="imagenet")
parser.add_argument("--seed",type=int,default=11)
args=parser.parse_args(); cfg=load_config(args.config); root=cfg["data"]["root"]
output=cfg["project"]["output_dir"]; _,_,test=create_or_load_split(root,output/"split_manifest.csv",cfg["data"]["validation_fraction"],cfg["data"]["split_seed"])
pretrained=bool(cfg["experiments"][args.model]); checkpoint=output/f"{args.model}_seed{args.seed}"/"best.pt"
model=ResNet18UNet(pretrained).cpu().eval(); state=torch.load(checkpoint,map_location="cpu",weights_only=False); model.load_state_dict(state["model"])
dataset=PetSegmentationDataset(root,test,cfg["data"]["image_size"],False,cfg["data"]["ignore_index"]); x=dataset[0][0].unsqueeze(0)
with torch.inference_mode():
    for _ in range(5): model(x)
    times=[]
    for _ in range(cfg["inference"]["cpu_latency_repeats"]):
        start=time.perf_counter(); model(x); times.append((time.perf_counter()-start)*1000)
print(f"CPU model-only median: {np.median(times):.2f} ms; p90: {np.percentile(times,90):.2f} ms")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}; checkpoint: {checkpoint.stat().st_size/1024**2:.2f} MB")
