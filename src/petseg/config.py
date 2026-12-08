from pathlib import Path
from typing import Any
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    project_root = path.parent.parent
    data_root = Path(cfg["data"]["root"]).expanduser()
    output_root = Path(cfg["project"]["output_dir"]).expanduser()
    if not data_root.is_absolute():
        data_root = (project_root / data_root).resolve()
    if not output_root.is_absolute():
        output_root = (project_root / output_root).resolve()
    cfg["data"]["root"] = data_root
    cfg["project"]["output_dir"] = output_root
    return cfg


def select_device(requested: str = "auto"):
    import torch
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        if requested == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested, but it is not available on this Mac.")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
