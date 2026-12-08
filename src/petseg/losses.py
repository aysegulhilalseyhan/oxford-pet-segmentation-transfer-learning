import torch
import torch.nn.functional as F


def masked_bce_dice_loss(logits: torch.Tensor,target: torch.Tensor,ignore_index: int=255) -> torch.Tensor:
    valid=target!=ignore_index
    if not torch.any(valid):
        raise ValueError("Batch contains no valid pixels after boundary masking")
    truth=(target==1).float()
    bce_map=F.binary_cross_entropy_with_logits(logits[:,0],truth,reduction="none")
    bce=bce_map[valid].mean()
    probabilities=torch.sigmoid(logits[:,0])[valid]
    truth_valid=truth[valid]
    dice=1-(2*(probabilities*truth_valid).sum()+1e-6)/(probabilities.sum()+truth_valid.sum()+1e-6)
    return bce+dice
