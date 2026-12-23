"""
Metrics for all three tasks, plus a helper to report in-domain vs
out-of-domain (cross-location) results side by side — this is the
core evidence needed for the domain-shift novelty claim.
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score


def multilabel_f1(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5):
    preds_bin = (torch.sigmoid(preds) > threshold).cpu().numpy()
    targets_np = targets.cpu().numpy()
    return f1_score(targets_np, preds_bin, average="micro", zero_division=0)


def multilabel_map(preds: torch.Tensor, targets: torch.Tensor):
    probs = torch.sigmoid(preds).cpu().numpy()
    targets_np = targets.cpu().numpy()
    return average_precision_score(targets_np, probs, average="micro")


def mean_iou(preds: torch.Tensor, targets: torch.Tensor, num_classes: int):
    """preds: (N,C,H,W) logits or (N,H,W) predicted class indices; targets: (N,H,W) int labels"""
    pred_labels = preds.argmax(dim=1) if preds.ndim == 4 else preds
    ious = []
    for cls in range(num_classes):
        pred_mask = pred_labels == cls
        target_mask = targets == cls
        intersection = (pred_mask & target_mask).sum().item()
        union = (pred_mask | target_mask).sum().item()
        if union == 0:
            continue
        ious.append(intersection / union)
    return float(np.mean(ious)) if ious else 0.0


def domain_shift_report(in_domain_metric: float, ood_metric: float, metric_name: str = "mIoU"):
    """Report the generalization gap used throughout the project's
    cross-location domain-shift experiments."""
    gap = in_domain_metric - ood_metric
    gap_pct = (gap / in_domain_metric * 100) if in_domain_metric else 0.0
    return {
        "metric": metric_name,
        "in_domain": in_domain_metric,
        "out_of_domain": ood_metric,
        "absolute_gap": gap,
        "relative_gap_pct": gap_pct,
    }
