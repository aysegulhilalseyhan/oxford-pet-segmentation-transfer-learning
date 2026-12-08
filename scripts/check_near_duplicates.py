import argparse
from itertools import combinations
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from tqdm.auto import tqdm
from petseg.config import load_config
from petseg.data import official_lists,breed_of

parser=argparse.ArgumentParser(description="Find near-duplicate candidate pairs using 64-bit difference hashes")
parser.add_argument("--config",default="configs/default.yaml")
parser.add_argument("--distance",type=int,default=4,help="Maximum Hamming distance for a candidate pair")
args=parser.parse_args(); cfg=load_config(args.config); root=cfg["data"]["root"]
all_ids,_,_=official_lists(root)
manifest_path=cfg["project"]["output_dir"]/"split_manifest.csv"
manifest=pd.read_csv(manifest_path).set_index("image_id").split.to_dict() if manifest_path.exists() else {}

def difference_hash(path):
    image=Image.open(path).convert("L").resize((9,8),Image.Resampling.LANCZOS)
    pixels=np.asarray(image,dtype=np.int16)
    bits=(pixels[:,1:]>pixels[:,:-1]).ravel()
    value=0
    for bit in bits: value=(value<<1)|int(bit)
    return value

hashes=[]
for image_id in tqdm(all_ids,desc="Hashing official images"):
    hashes.append(difference_hash(root/"images"/f"{image_id}.jpg"))
candidates=[]
for i,j in tqdm(combinations(range(len(all_ids)),2),total=len(all_ids)*(len(all_ids)-1)//2,desc="Comparing hashes"):
    distance=(hashes[i]^hashes[j]).bit_count()
    if distance<=args.distance:
        first,second=all_ids[i],all_ids[j]
        candidates.append({"image_id_1":first,"image_id_2":second,"breed_1":breed_of(first),"breed_2":breed_of(second),
                           "hamming_distance":distance,"split_1":manifest.get(first,"not_created"),
                           "split_2":manifest.get(second,"not_created"),
                           "cross_split":manifest.get(first)!=manifest.get(second) if manifest else False})
out=cfg["project"]["output_dir"]/"near_duplicate_candidates.csv"; out.parent.mkdir(parents=True,exist_ok=True)
pd.DataFrame(candidates).to_csv(out,index=False)
print(f"Candidate pairs: {len(candidates)} | saved to {out}")
print("Review candidates manually; perceptual-hash matches are not proof of duplicate images.")
