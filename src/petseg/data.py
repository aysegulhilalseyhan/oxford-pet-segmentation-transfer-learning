from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF, InterpolationMode


def read_ids(path: Path) -> list[str]:
    ids=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if line and not line.startswith("#"):
            ids.append(line.split()[0])
    return ids


def breed_of(image_id: str) -> str:
    return image_id.rsplit("_", 1)[0]


def official_lists(data_root: Path) -> tuple[list[str], list[str], list[str]]:
    annotations=data_root/"annotations"
    all_ids=read_ids(annotations/"list.txt")
    trainval_ids=read_ids(annotations/"trainval.txt")
    test_ids=read_ids(annotations/"test.txt")
    if len(all_ids)!=len(set(all_ids)):
        raise ValueError("Duplicate IDs found in annotations/list.txt")
    if set(trainval_ids)&set(test_ids):
        raise ValueError("Official trainval and test lists overlap")
    if set(trainval_ids)|set(test_ids)!=set(all_ids):
        raise ValueError("Official trainval/test IDs do not equal master list IDs")
    return all_ids,trainval_ids,test_ids


def create_or_load_split(data_root: Path, manifest_path: Path, val_fraction: float=0.10,
                         seed: int=2026, exclude_ids: set[str] | None=None) -> tuple[list[str],list[str],list[str]]:
    all_ids,trainval_ids,test_ids=official_lists(data_root)
    manifest_path.parent.mkdir(parents=True,exist_ok=True)
    excluded=set(exclude_ids or ())
    unknown_exclusions=excluded-set(all_ids)
    if unknown_exclusions:
        raise ValueError(f"Excluded IDs are not in the official master list: {sorted(unknown_exclusions)[:10]}")
    if manifest_path.exists():
        frame=pd.read_csv(manifest_path)
        required={"image_id","split"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Split manifest must contain {sorted(required)}")
        if frame["image_id"].duplicated().any():
            raise ValueError("Saved split manifest contains duplicate image IDs")
        split_names=set(frame["split"].dropna().unique())
        if not split_names.issubset({"train","validation","test","excluded_mask","excluded_near_duplicate"}):
            raise ValueError(f"Saved split manifest contains unknown split names: {sorted(split_names)}")
        train_ids=frame.loc[frame.split=="train","image_id"].astype(str).tolist()
        val_ids=frame.loc[frame.split=="validation","image_id"].astype(str).tolist()
        saved_test=frame.loc[frame.split=="test","image_id"].astype(str).tolist()
        saved_excluded=set(frame.loc[frame.split.isin(["excluded_mask","excluded_near_duplicate"]),"image_id"].astype(str))
        if exclude_ids is not None and saved_excluded!=excluded:
            raise ValueError("Saved split manifest exclusions do not match the configured exclusions")
        if set(saved_test)|(saved_excluded&set(test_ids))!=set(test_ids) or set(train_ids)|set(val_ids)|(saved_excluded&set(trainval_ids))!=set(trainval_ids):
            raise ValueError("Saved split manifest does not partition the official lists; move it aside to rebuild")
    else:
        eligible_trainval=[i for i in trainval_ids if i not in excluded]
        eligible_test=[i for i in test_ids if i not in excluded]
        train_ids,val_ids=train_test_split(
            eligible_trainval,test_size=val_fraction,random_state=seed,
            stratify=[breed_of(i) for i in eligible_trainval]
        )
        frame=pd.DataFrame([(i,"train") for i in train_ids]+
                           [(i,"validation") for i in val_ids]+
                           [(i,"test") for i in eligible_test]+
                           [(i,"excluded_mask") for i in sorted(excluded)],columns=["image_id","split"])
        frame.sort_values(["split","image_id"]).to_csv(manifest_path,index=False)
    if set(train_ids)&set(val_ids):
        raise ValueError("Train and validation IDs overlap")
    return train_ids,val_ids,test_ids


def audit_dataset(data_root: Path, sample_size: int=100, seed: int=2026,
                  full: bool=False) -> dict:
    all_ids,trainval_ids,test_ids=official_lists(data_root)
    rng=random.Random(seed)
    checked=all_ids if full else rng.sample(all_ids,min(sample_size,len(all_ids)))
    missing=[]; mismatches=[]; values=Counter(); no_pet=[]; no_background=[]; single_class=[]
    corrupt_images=[]; corrupt_masks=[]; image_modes=Counter(); resolutions=Counter(); aspect_ratios=[]
    exact_hashes=defaultdict(list)
    for image_id in checked:
        image_path=data_root/"images"/f"{image_id}.jpg"
        mask_path=data_root/"annotations"/"trimaps"/f"{image_id}.png"
        if not image_path.is_file() or not mask_path.is_file():
            missing.append(image_id); continue
        try:
            with Image.open(image_path) as image:
                image.load()  # Force full JPEG decoding, not only header parsing.
                image_size=image.size
                image_modes[image.mode]+=1
                resolutions[f"{image.width}x{image.height}"]+=1
                aspect_ratios.append(image.width/image.height)
            if full:
                digest=hashlib.sha256()
                with image_path.open("rb") as stream:
                    for block in iter(lambda:stream.read(1024*1024),b""):
                        digest.update(block)
                exact_hashes[digest.hexdigest()].append(image_id)
        except (OSError,ValueError):
            corrupt_images.append(image_id)
            continue
        try:
            with Image.open(mask_path) as mask:
                mask.load()
                if image_size!=mask.size:
                    mismatches.append(image_id)
                unique=np.unique(np.asarray(mask))
                values.update(unique.tolist())
                if 1 not in unique:
                    no_pet.append(image_id)
                if 2 not in unique:
                    no_background.append(image_id)
                if len(unique)==1:
                    single_class.append(image_id)
        except (OSError,ValueError):
            corrupt_masks.append(image_id)
    if missing:
        raise FileNotFoundError(f"Missing official image/trimap pairs (first 10): {missing[:10]}")
    if mismatches:
        raise ValueError(f"Image-mask dimensions differ (first 10): {mismatches[:10]}")
    unexpected=set(values)-{1,2,3}
    if unexpected:
        raise ValueError(f"Unexpected trimap pixel IDs: {sorted(unexpected)}")
    breeds=Counter(breed_of(i) for i in all_ids)
    species_counts=Counter("cat" if breed_of(i)[0].isupper() else "dog" for i in all_ids)
    exact_duplicate_groups=[sorted(ids) for ids in exact_hashes.values() if len(ids)>1]
    return {"official_pairs":len(all_ids),"trainval_pool":len(trainval_ids),"official_test":len(test_ids),
            "breed_count":len(breeds),"min_per_breed":min(breeds.values()),"max_per_breed":max(breeds.values()),
            "checked_pairs":len(checked),"mask_values_observed":sorted(values),
            "species_image_counts":dict(sorted(species_counts.items())),
            "image_mode_counts":dict(sorted(image_modes.items())),
            "image_resolution_counts_top10":dict(resolutions.most_common(10)),
            "image_width_range":[min((int(k.split('x')[0]) for k in resolutions),default=0),max((int(k.split('x')[0]) for k in resolutions),default=0)],
            "image_height_range":[min((int(k.split('x')[1]) for k in resolutions),default=0),max((int(k.split('x')[1]) for k in resolutions),default=0)],
            "image_aspect_ratio_min_mean_max":[float(min(aspect_ratios)),float(np.mean(aspect_ratios)),float(max(aspect_ratios))] if aspect_ratios else [],
            "corrupt_image_count":len(corrupt_images),"corrupt_image_ids":corrupt_images,
            "corrupt_mask_count":len(corrupt_masks),"corrupt_mask_ids":corrupt_masks,
            "exact_duplicate_group_count":len(exact_duplicate_groups),"exact_duplicate_groups":exact_duplicate_groups,
            "masks_missing_pet_id1":len(no_pet),"masks_missing_background_id2":len(no_background),
            "single_class_masks":len(single_class),"single_class_mask_ids":single_class,
            "masks_missing_pet_id1_ids":no_pet,"masks_missing_background_id2_ids":no_background,
            "unlisted_jpg_files":len({p.stem for p in (data_root/"images").glob("*.jpg")}-set(all_ids)),
            "unlisted_trimap_files":len({p.stem for p in (data_root/"annotations"/"trimaps").glob("*.png")}-set(all_ids))}


class PetSegmentationDataset(Dataset):
    def __init__(self,data_root: Path,image_ids: list[str],image_size: int=224,
                 augment: bool=False,ignore_index: int=255):
        self.data_root=Path(data_root); self.image_ids=list(image_ids)
        self.image_size=image_size; self.augment=augment; self.ignore_index=ignore_index
    def __len__(self): return len(self.image_ids)
    def __getitem__(self,index):
        image_id=self.image_ids[index]
        image=Image.open(self.data_root/"images"/f"{image_id}.jpg").convert("RGB")
        mask=Image.open(self.data_root/"annotations"/"trimaps"/f"{image_id}.png")
        image=TF.resize(image,[self.image_size,self.image_size],interpolation=InterpolationMode.BILINEAR)
        mask=TF.resize(mask,[self.image_size,self.image_size],interpolation=InterpolationMode.NEAREST)
        if self.augment:
            if random.random()<0.5:
                image=TF.hflip(image); mask=TF.hflip(mask)
            angle=random.uniform(-10.0,10.0)
            image=TF.rotate(image,angle,interpolation=InterpolationMode.BILINEAR,fill=0)
            mask=TF.rotate(mask,angle,interpolation=InterpolationMode.NEAREST,fill=3)
        image_tensor=TF.to_tensor(image)
        image_tensor=TF.normalize(image_tensor,[0.485,0.456,0.406],[0.229,0.224,0.225])
        raw=torch.as_tensor(np.asarray(mask,dtype=np.uint8).copy(),dtype=torch.long)
        target=torch.full_like(raw,self.ignore_index)
        target[raw==1]=1  # pet foreground
        target[raw==2]=0  # background
        return image_tensor,target,image_id


def make_loaders(data_root: Path,train_ids: list[str],val_ids: list[str],test_ids: list[str],
                 cfg: dict,seed: int,train_augmentation: bool=True):
    dcfg=cfg["data"]; tcfg=cfg["training"]
    train_ds=PetSegmentationDataset(data_root,train_ids,dcfg["image_size"],train_augmentation,dcfg["ignore_index"])
    val_ds=PetSegmentationDataset(data_root,val_ids,dcfg["image_size"],False,dcfg["ignore_index"])
    test_ds=PetSegmentationDataset(data_root,test_ids,dcfg["image_size"],False,dcfg["ignore_index"])
    generator=torch.Generator().manual_seed(seed)
    common={"batch_size":tcfg["batch_size"],"num_workers":tcfg["num_workers"],
            "pin_memory":torch.cuda.is_available(),"persistent_workers":tcfg["num_workers"]>0}
    train_loader=DataLoader(train_ds,shuffle=True,generator=generator,**common)
    val_loader=DataLoader(val_ds,shuffle=False,**common)
    test_loader=DataLoader(test_ds,shuffle=False,**common)
    return train_loader,val_loader,test_loader
