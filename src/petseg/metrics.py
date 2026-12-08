import numpy as np
import torch


def confusion_matrix_binary(prediction: torch.Tensor,target: torch.Tensor,ignore_index: int=255) -> np.ndarray:
    valid=target!=ignore_index
    # Move only metric values to CPU; torch.bincount is not implemented on every MPS build.
    truth=target[valid].long().detach().cpu()
    pred=prediction[valid].long().detach().cpu()
    return torch.bincount(truth*2+pred,minlength=4).reshape(2,2).numpy()


def metrics_from_confusion(cm: np.ndarray) -> dict[str,float]:
    cm=np.asarray(cm,dtype=np.float64)
    union=cm.sum(axis=0)+cm.sum(axis=1)-np.diag(cm)
    iou=np.divide(np.diag(cm),union,out=np.zeros(2,dtype=np.float64),where=union>0)
    tp=cm[1,1]
    precision=tp/(cm[:,1].sum()+1e-12)
    recall=tp/(cm[1,:].sum()+1e-12)
    dice=2*tp/(cm[1,:].sum()+cm[:,1].sum()+1e-12)
    return {"mIoU":float(iou.mean()),"background_IoU":float(iou[0]),"pet_IoU":float(iou[1]),
            "pet_Dice":float(dice),"pet_precision":float(precision),"pet_recall":float(recall)}


def per_image_metrics(prediction: torch.Tensor,target: torch.Tensor,ignore_index: int=255) -> dict[str,float]:
    return metrics_from_confusion(confusion_matrix_binary(prediction,target,ignore_index))
