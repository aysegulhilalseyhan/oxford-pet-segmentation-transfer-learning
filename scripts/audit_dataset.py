import argparse, json
from pathlib import Path
from petseg.config import load_config
from petseg.data import audit_dataset,create_or_load_split

parser=argparse.ArgumentParser(description="Audit Oxford-IIIT Pet images and trimaps")
parser.add_argument("--config",default="configs/default.yaml")
parser.add_argument("--full",action="store_true",help="Read every official image-mask pair; slower than sample audit")
args=parser.parse_args()
cfg=load_config(args.config); root=cfg["data"]["root"]
result=audit_dataset(root,sample_size=100,seed=cfg["data"]["split_seed"],full=args.full)
out=cfg["project"]["output_dir"]/"dataset_audit.json"; out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(result,indent=2),encoding="utf-8")
train,val,test=create_or_load_split(root,out.parent/"split_manifest.csv",cfg["data"]["validation_fraction"],cfg["data"]["split_seed"])
print(json.dumps(result,indent=2)); print(f"Split counts: train={len(train)}, validation={len(val)}, test={len(test)}")
