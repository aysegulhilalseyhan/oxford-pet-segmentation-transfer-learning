from __future__ import annotations
from contextlib import nullcontext
import json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # CSV histories remain available if the optional UI package is missing.
    SummaryWriter=None
from .data import make_loaders
from .losses import masked_bce_dice_loss
from .metrics import confusion_matrix_binary,metrics_from_confusion
from .model import ResNet18UNet


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False


def autocast_context(device,enabled: bool):
    if device.type=="cuda" and enabled:
        return torch.autocast(device_type="cuda",dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def evaluate_model(model,loader,device,ignore_index: int,amp: bool=False):
    model.eval(); pooled=np.zeros((2,2),dtype=np.int64); image_rows=[]; losses=[]; count=0
    for images,targets,image_ids in tqdm(loader,desc="Validation",leave=False):
        images=images.to(device,non_blocking=device.type=="cuda")
        targets=targets.to(device,non_blocking=device.type=="cuda")
        with autocast_context(device,amp): logits=model(images)
        loss=masked_bce_dice_loss(logits,targets,ignore_index)
        losses.append(float(loss.item())*len(image_ids)); count+=len(image_ids)
        predictions=(logits[:,0]>=0).long()
        for index,image_id in enumerate(image_ids):
            cm=confusion_matrix_binary(predictions[index],targets[index],ignore_index)
            pooled+=cm
            image_rows.append({"image_id":image_id,**metrics_from_confusion(cm)})
    per_image=pd.DataFrame(image_rows)
    aggregate=metrics_from_confusion(pooled)
    aggregate["macro_image_mIoU"]=float(per_image["mIoU"].mean())
    aggregate["loss"]=float(sum(losses)/max(count,1))
    return aggregate,per_image,pooled


def _atomic_torch_save(obj,path: Path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    torch.save(obj,temp); os.replace(temp,path)


def run_one_experiment(config_name: str,pretrained: bool,seed: int,cfg: dict,train_ids,val_ids,test_ids,device,
                       train_augmentation: bool=True,freeze_encoder: bool=False):
    seed_everything(seed)
    data_root=cfg["data"]["root"]; train_cfg=cfg["training"]
    train_loader,val_loader,_=make_loaders(data_root,train_ids,val_ids,test_ids,cfg,seed,train_augmentation)
    model=ResNet18UNet(pretrained=pretrained).to(device)
    encoder_params=list(model.conv1.parameters())+list(model.bn1.parameters())+list(model.layer1.parameters())+list(model.layer2.parameters())+list(model.layer3.parameters())+list(model.layer4.parameters())
    if freeze_encoder:
        for parameter in encoder_params:
            parameter.requires_grad_(False)
    encoder_ids={id(p) for p in encoder_params}
    decoder_params=[p for p in model.parameters() if id(p) not in encoder_ids]
    parameter_groups=([{"params":decoder_params,"lr":train_cfg["decoder_lr"]}] if freeze_encoder else [
        {"params":encoder_params,"lr":train_cfg["encoder_lr"]},
        {"params":decoder_params,"lr":train_cfg["decoder_lr"]}])
    optimizer=torch.optim.AdamW(parameter_groups,weight_decay=train_cfg["weight_decay"])
    max_epochs=train_cfg["max_epochs"]
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max_epochs)
    amp=bool(train_cfg.get("mixed_precision",True) and device.type=="cuda")
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    # output_dir already points to the runs/ directory (for example, project/runs).
    run_dir=cfg["project"]["output_dir"]/f"{config_name}_seed{seed}"
    run_dir.mkdir(parents=True,exist_ok=True)
    latest=run_dir/"latest.pt"; best_path=run_dir/"best.pt"
    writer=SummaryWriter(log_dir=str(run_dir/"tensorboard")) if SummaryWriter is not None else None
    if writer is None:
        print("TensorBoard package unavailable; per-epoch CSV history will still be saved.")
    history=[]; start_epoch=0; best=-1.0
    signature={
        "config":config_name,"seed":seed,"pretrained":pretrained,
        "data_root":str(cfg["data"]["root"]),"image_size":cfg["data"]["image_size"],
        "validation_fraction":cfg["data"]["validation_fraction"],
        "split_seed":cfg["data"]["split_seed"],
        "batch_size":train_cfg["batch_size"],"max_epochs":max_epochs,
        "encoder_lr":train_cfg["encoder_lr"],"decoder_lr":train_cfg["decoder_lr"],
        "weight_decay":train_cfg["weight_decay"],
        "mixed_precision":bool(train_cfg.get("mixed_precision",True)),
        "train_augmentation":bool(train_augmentation),
        "freeze_encoder":bool(freeze_encoder),
        "ignore_index":cfg["data"]["ignore_index"],
    }
    if latest.exists():
        state=torch.load(latest,map_location=device,weights_only=False)
        if state["signature"]!=signature:
            raise ValueError(f"Checkpoint settings differ for {run_dir}; move that run folder before changing settings.")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]); scaler.load_state_dict(state["scaler"])
        history=state["history"]; start_epoch=state["epoch"]; best=state["best_val_mIoU"]
        if state.get("loader_generator") is not None:
            train_loader.generator.set_state(state["loader_generator"].cpu())
        if state.get("torch_rng") is not None: torch.set_rng_state(state["torch_rng"].cpu())
        print(f"Resuming {config_name} seed {seed} at epoch {start_epoch+1}")
    for epoch in range(start_epoch,max_epochs):
        model.train()
        if freeze_encoder:
            # Freeze both encoder weights and BatchNorm running statistics.
            for module in [model.conv1,model.bn1,model.layer1,model.layer2,model.layer3,model.layer4]:
                module.eval()
        losses=[]
        progress=tqdm(train_loader,desc=f"{config_name} seed {seed} | epoch {epoch+1}/{max_epochs}")
        for images,targets,_ in progress:
            images=images.to(device,non_blocking=device.type=="cuda")
            targets=targets.to(device,non_blocking=device.type=="cuda")
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device,amp):
                logits=model(images); loss=masked_bce_dice_loss(logits,targets,cfg["data"]["ignore_index"])
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            losses.append(float(loss.detach().item())); progress.set_postfix(loss=f"{losses[-1]:.3f}")
        scheduler.step()
        validation,_,_=evaluate_model(model,val_loader,device,cfg["data"]["ignore_index"],amp)
        encoder_lr=0.0 if freeze_encoder else optimizer.param_groups[0]["lr"]
        decoder_lr=optimizer.param_groups[-1]["lr"]
        row={"config":config_name,"seed":seed,"epoch":epoch+1,"train_loss":float(np.mean(losses)),
             "val_loss":validation["loss"],"val_mIoU":validation["macro_image_mIoU"],
             "val_pet_Dice":validation["pet_Dice"],"encoder_lr":encoder_lr,"decoder_lr":decoder_lr}
        history.append(row); pd.DataFrame(history).to_csv(run_dir/"history.csv",index=False)
        if writer is not None:
            for tag,key in (("loss/train","train_loss"),("loss/validation","val_loss"),
                            ("metrics/validation_macro_image_mIoU","val_mIoU"),
                            ("metrics/validation_pet_Dice","val_pet_Dice"),
                            ("learning_rate/encoder","encoder_lr"),("learning_rate/decoder","decoder_lr")):
                writer.add_scalar(tag,row[key],epoch+1)
        if row["val_mIoU"]>best:
            best=row["val_mIoU"]
            _atomic_torch_save({"model":model.state_dict(),"config":config_name,"seed":seed,
                                "epoch":epoch+1,"val_mIoU":best,"pretrained":pretrained,
                                "freeze_encoder":freeze_encoder,"train_augmentation":train_augmentation},best_path)
        state={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
               "scaler":scaler.state_dict(),"epoch":epoch+1,"best_val_mIoU":best,"history":history,
               "signature":signature,"loader_generator":train_loader.generator.get_state(),"torch_rng":torch.get_rng_state()}
        _atomic_torch_save(state,latest)
        print(f"Epoch {epoch+1}: train loss {row['train_loss']:.4f}, validation mIoU {row['val_mIoU']:.4f}, best {best:.4f}")
    (run_dir/"complete.json").write_text(json.dumps({**signature,"best_val_mIoU":best},indent=2),encoding="utf-8")
    if writer is not None:
        writer.flush(); writer.close()
    return pd.DataFrame(history)


def run_experiments(cfg,train_ids,val_ids,test_ids,device,selected: list[str]|None=None):
    configs=cfg["experiments"]
    selected=selected or list(configs)
    histories=[]
    for config_name in selected:
        if config_name not in configs: raise ValueError(f"Unknown configuration {config_name!r}")
        experiment=configs[config_name]
        if isinstance(experiment,dict):
            pretrained=bool(experiment.get("pretrained",False))
            train_augmentation=bool(experiment.get("augmentation",True))
            freeze_encoder=bool(experiment.get("freeze_encoder",False))
        else:
            pretrained=bool(experiment)
            train_augmentation=True
            freeze_encoder=False
        for seed in cfg["training"]["seeds"]:
            completed=cfg["project"]["output_dir"]/f"{config_name}_seed{seed}"/"complete.json"
            if completed.is_file():
                print(f"Skipping completed {config_name} seed {seed}")
                continue
            histories.append(run_one_experiment(config_name,pretrained,seed,cfg,train_ids,val_ids,test_ids,device,
                                                train_augmentation,freeze_encoder))
    return histories
