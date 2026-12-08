from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF,InterpolationMode
from .data import PetSegmentationDataset
from .metrics import confusion_matrix_binary,metrics_from_confusion
from .model import ResNet18UNet


def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def _prediction_metadata(checkpoint_path: Path,test_ids: list[str],image_size: int) -> dict:
    id_hash=hashlib.sha256("\n".join(test_ids).encode("utf-8")).hexdigest()
    return {"checkpoint_sha256":_sha256(checkpoint_path),"test_ids_sha256":id_hash,
            "image_size":int(image_size),"threshold":0.5}

@torch.no_grad()
def save_predictions_for_run(config_name,seed,pretrained,cfg,test_ids,device):
    output_root=cfg["project"]["output_dir"]
    run_dir=output_root/f"{config_name}_seed{seed}"
    checkpoint_path=run_dir/"best.pt"
    if not checkpoint_path.exists(): raise FileNotFoundError(f"Missing trained checkpoint: {checkpoint_path}")
    # The trained checkpoint already includes the complete encoder. Avoid fetching
    # ImageNet weights again during inference; this also makes offline evaluation work.
    model=ResNet18UNet(pretrained=False).to(device).eval()
    checkpoint=torch.load(checkpoint_path,map_location=device,weights_only=False)
    model.load_state_dict(checkpoint["model"])
    dataset=PetSegmentationDataset(cfg["data"]["root"],test_ids,cfg["data"]["image_size"],False,cfg["data"]["ignore_index"])
    loader=DataLoader(dataset,batch_size=cfg["training"]["batch_size"],shuffle=False,num_workers=cfg["training"]["num_workers"])
    predictions=[]; image_ids=[]
    for images,_,ids in tqdm(loader,desc=f"Test inference {config_name} seed {seed}"):
        images=images.to(device,non_blocking=device.type=="cuda")
        logits=model(images)
        predictions.extend((logits[:,0]>=0).to(torch.uint8).cpu().numpy())
        image_ids.extend(ids)
    pred_path=output_root/"test_predictions"/f"{config_name}_seed{seed}.npz"
    pred_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(pred_path,image_ids=np.asarray(image_ids),predictions=np.asarray(predictions,dtype=np.uint8))
    metadata=_prediction_metadata(checkpoint_path,test_ids,cfg["data"]["image_size"])
    pred_path.with_suffix(".meta.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return pred_path


def recompute_prediction_file(pred_path,data_root,image_size,ignore_index):
    stored=np.load(pred_path); image_ids=stored["image_ids"].tolist(); predictions=stored["predictions"]
    image_rows=[]; pooled=np.zeros((2,2),dtype=np.int64)
    for image_id,pred_np in tqdm(zip(image_ids,predictions),total=len(image_ids),desc="Recomputing saved test metrics"):
        mask=Image.open(Path(data_root)/"annotations"/"trimaps"/f"{image_id}.png")
        mask=TF.resize(mask,[image_size,image_size],interpolation=InterpolationMode.NEAREST)
        raw=torch.as_tensor(np.asarray(mask,dtype=np.uint8).copy(),dtype=torch.long)
        target=torch.full_like(raw,ignore_index); target[raw==1]=1; target[raw==2]=0
        pred=torch.as_tensor(pred_np,dtype=torch.long)
        cm=confusion_matrix_binary(pred,target,ignore_index); pooled+=cm
        image_rows.append({"image_id":image_id,**metrics_from_confusion(cm)})
    frame=pd.DataFrame(image_rows); result=metrics_from_confusion(pooled)
    result["macro_image_mIoU"]=float(frame.mIoU.mean())
    return result,frame,pooled


def evaluate_all_runs(cfg,test_ids,device,selected: list[str] | None=None):
    output_root=cfg["project"]["output_dir"]
    prediction_dir=output_root/"test_predictions"; prediction_dir.mkdir(parents=True,exist_ok=True)
    rows=[]; frames={}; matrices={}
    selected=selected or list(cfg["experiments"])
    for config_name in selected:
        if config_name not in cfg["experiments"]:
            raise ValueError(f"Unknown experiment configuration: {config_name}")
        for seed in cfg["training"]["seeds"]:
            pred_path=prediction_dir/f"{config_name}_seed{seed}.npz"
            checkpoint_path=output_root/f"{config_name}_seed{seed}"/"best.pt"
            metadata_path=pred_path.with_suffix(".meta.json")
            expected=_prediction_metadata(checkpoint_path,test_ids,cfg["data"]["image_size"])
            cache_ok=False
            if pred_path.exists() and metadata_path.exists():
                try:
                    cache_ok=json.loads(metadata_path.read_text(encoding="utf-8"))==expected
                except (OSError,json.JSONDecodeError):
                    cache_ok=False
            if not cache_ok:
                save_predictions_for_run(config_name,seed,bool(cfg["experiments"][config_name]),cfg,test_ids,device)
            result,frame,cm=recompute_prediction_file(pred_path,cfg["data"]["root"],cfg["data"]["image_size"],cfg["data"]["ignore_index"])
            rows.append({"config":config_name,"seed":seed,**result})
            frames[(config_name,seed)]=frame; matrices[(config_name,seed)]=cm
            frame.to_csv(prediction_dir/f"{config_name}_seed{seed}_per_image.csv",index=False)
            pd.DataFrame(cm,index=["true_background","true_pet"],
                         columns=["pred_background","pred_pet"]).to_csv(
                             output_root/f"confusion_matrix_{config_name}_seed{seed}.csv")
    table=pd.DataFrame(rows).drop(columns=["confusion_matrix"],errors="ignore")
    summary=table.groupby("config").agg(
        test_mIoU_mean=("macro_image_mIoU","mean"),test_mIoU_std=("macro_image_mIoU","std"),
        pet_Dice_mean=("pet_Dice","mean"),pet_Dice_std=("pet_Dice","std"),
        pet_precision_mean=("pet_precision","mean"),pet_recall_mean=("pet_recall","mean"),
        pet_IoU_mean=("pet_IoU","mean")).reset_index()
    if set(selected)==set(cfg["experiments"]):
        table.to_csv(output_root/"test_metrics_by_run.csv",index=False)
        summary.to_csv(output_root/"test_summary.csv",index=False)
    # Keep the standard confusion artifact interpretable: it represents the
    # ImageNet-initialized reference run, never a sum over different models.
    primary_seed=cfg["training"]["seeds"][0]
    primary_key=("imagenet",primary_seed)
    if primary_key in matrices:
        pooled=matrices[primary_key]
        pd.DataFrame(pooled,index=["true_background","true_pet"],
                     columns=["pred_background","pred_pet"]).to_csv(output_root/"pooled_confusion.csv")
    elif (output_root/"pooled_confusion.csv").exists():
        pooled=pd.read_csv(output_root/"pooled_confusion.csv",index_col=0).to_numpy()
    else:
        pooled=next(iter(matrices.values()))
    return table,summary,frames,matrices,pooled
