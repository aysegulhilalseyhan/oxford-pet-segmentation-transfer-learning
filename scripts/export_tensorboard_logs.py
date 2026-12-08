"""Recreate TensorBoard scalar event files from completed per-epoch CSV histories."""
import argparse
from pathlib import Path

import pandas as pd

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError as exc:
    raise SystemExit("Install the declared dependency first: python -m pip install tensorboard") from exc

from petseg.config import load_config

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config",default="configs/default.yaml")
args=parser.parse_args()
cfg=load_config(args.config)
root=Path(cfg["project"]["output_dir"])
written=0
for name in cfg["experiments"]:
    for seed in cfg["training"]["seeds"]:
        run_dir=root/f"{name}_seed{seed}"
        history_path=run_dir/"history.csv"
        if not history_path.is_file():
            print(f"Skip {name} seed {seed}: no history.csv")
            continue
        frame=pd.read_csv(history_path)
        event_dir=root/"tensorboard_from_history"/f"{name}_seed{seed}"
        with SummaryWriter(log_dir=str(event_dir)) as writer:
            for row in frame.itertuples(index=False):
                step=int(row.epoch)
                for tag,value in (
                    ("loss/train",row.train_loss),
                    ("loss/validation",row.val_loss),
                    ("metrics/validation_macro_image_mIoU",row.val_mIoU),
                    ("metrics/validation_pet_Dice",row.val_pet_Dice),
                    ("learning_rate/encoder",row.encoder_lr),
                    ("learning_rate/decoder",row.decoder_lr),
                ):
                    writer.add_scalar(tag,float(value),step)
        written+=1
        print(f"Wrote TensorBoard events: {event_dir}")
print(f"Completed histories exported: {written}")
