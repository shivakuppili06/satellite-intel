"""
Evaluate saved checkpoints across classification, segmentation, cloud, or all
three heads (multitask), using src/utils/metrics.py.

Usage:
    # Evaluate a multitask checkpoint on all 3 tasks
    python scripts/evaluate.py --task multitask --checkpoint outputs/checkpoints/multitask_epoch50.pt

    # Evaluate a single-task checkpoint
    python scripts/evaluate.py --task classification --checkpoint outputs/checkpoints/classification_epoch50.pt
    python scripts/evaluate.py --task segmentation --checkpoint outputs/checkpoints/segmentation_epoch50.pt

    # Compare in-domain (Benin) vs OOD-probe (South Africa) checkpoints
    python scripts/evaluate.py --task segmentation \
        --checkpoint outputs/checkpoints/multitask_epoch50.pt \
        --ood-checkpoint outputs/checkpoints/multitask_epoch50_ood_probe_best.pt
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets import (
    CloudSEN12Dataset,
    GeoBenchClassificationDataset,
    GeoBenchSegmentationDataset,
)
from src.models import MultiTaskSatelliteNet
from src.utils.metrics import (
    domain_shift_report,
    multilabel_f1,
    multilabel_map,
)


def _normalize_split(task: str, cfg: dict, split: Optional[str]) -> str:
    if task == "cloud":
        return split or cfg["data"]["cloud"].get("available_split", "val")
    if split is None or split == "val":
        return "valid"
    return split


def build_eval_dataset(task: str, cfg: dict, split: Optional[str] = None, ood: bool = False):
    geobench_dir = cfg["data"]["geobench_dir"]
    resolved_split = _normalize_split(task, cfg, split)

    if task == "classification":
        d = cfg["data"]["classification"]
        return GeoBenchClassificationDataset(
            geobench_dir=geobench_dir,
            dataset_name=d["dataset_name"],
            benchmark_subdir=d["benchmark_subdir"],
            split=resolved_split,
            band_names=d.get("bands"),
        )
    elif task == "segmentation":
        d = cfg["data"]["segmentation"]
        dataset_name = d["test_dataset_name"] if ood else d["train_dataset_name"]
        return GeoBenchSegmentationDataset(
            geobench_dir=geobench_dir,
            dataset_name=dataset_name,
            benchmark_subdir=d["benchmark_subdir"],
            split=resolved_split,
            band_names=d.get("bands"),
        )
    elif task == "cloud":
        d = cfg["data"]["cloud"]
        return CloudSEN12Dataset(processed_path=d["raw_path"], split=resolved_split)
    else:
        raise ValueError(f"Unknown task: {task}")


def load_checkpoint_model(
    checkpoint_path: Path,
    cfg: dict,
    device: torch.device,
) -> Tuple[MultiTaskSatelliteNet, Dict[str, torch.Tensor]]:
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)

    state = state.get("model_state_dict", state.get("state_dict", state))
    # Infer input channels and enabled heads directly from checkpoint tensor shapes
    # so both older epoch50.pt checkpoints and ablation/probe checkpoints load cleanly.
    in_channels = 4
    for key, tensor in state.items():
        if key.startswith("encoder.") and tensor.ndim == 4:
            in_channels = tensor.shape[1]
            break

    enable_cls = "classification_head.5.weight" in state
    enable_seg = "segmentation_head.final.weight" in state
    enable_cloud = "cloud_head.final.weight" in state

    num_cls = state["classification_head.5.weight"].shape[0] if enable_cls else cfg["data"]["classification"]["num_classes"]
    num_seg = state["segmentation_head.final.weight"].shape[0] if enable_seg else 7
    num_cloud = state["cloud_head.final.weight"].shape[0] if enable_cloud else cfg["data"]["cloud"]["num_classes"]

    model = MultiTaskSatelliteNet(
        encoder_name=cfg["model"]["encoder"],
        pretrained=False,
        in_channels=in_channels,
        num_classification_classes=num_cls,
        num_segmentation_classes=num_seg,
        num_cloud_classes=num_cloud,
        enable_classification=enable_cls,
        enable_segmentation=enable_seg,
        enable_cloud=enable_cloud,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, state


@torch.no_grad()
def evaluate_task(
    model: MultiTaskSatelliteNet,
    task: str,
    cfg: dict,
    device: torch.device,
    split: Optional[str] = None,
    ood: bool = False,
    batch_size: Optional[int] = None,
    max_batches: Optional[int] = None,
) -> dict:
    ds = build_eval_dataset(task, cfg, split=split, ood=ood)
    loader = DataLoader(
        ds,
        batch_size=batch_size or cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
    )

    use_amp = bool(cfg["training"].get("mixed_precision", False)) and device.type == "cuda"
    preds_list = []
    targets_list = []
    if task != "classification":
        n = ds.num_classes if hasattr(ds, "num_classes") else cfg["data"]["cloud"]["num_classes"]
        counts = torch.zeros(n*n, dtype=torch.long)
        samples = 0

    for step, (images, targets) in enumerate(tqdm(loader, desc=f"Eval {task}" + (" (OOD)" if ood else ""))):
        if max_batches is not None and step >= max_batches:
            break
        images = images.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images, task=task)

        if task == "classification":
            preds_list.append(logits.float().cpu())
            targets_list.append(targets.cpu())
        else:
            pred = logits.argmax(dim=1).cpu()
            if pred.shape != targets.shape or logits.shape[1] != n:
                raise ValueError("Segmentation output does not match dataset")
            counts += torch.bincount((targets.long()*n + pred).flatten(), minlength=n*n)
            samples += len(targets)

    if task == "classification":
        all_preds = torch.cat(preds_list, dim=0)
        all_targets = torch.cat(targets_list, dim=0)
        f1 = multilabel_f1(all_preds, all_targets)
        map_score = multilabel_map(all_preds, all_targets)
        return {
            "task": "classification",
            "split": _normalize_split(task, cfg, split),
            "samples": len(all_targets),
            "micro_f1": float(f1),
            "micro_map": float(map_score),
        }

    matrix = counts.reshape(n,n)
    union = matrix.sum(0) + matrix.sum(1) - matrix.diag()
    iou = matrix.diag().double()/union
    if not samples:
        raise ValueError("No evaluation samples")
    return {
        "task": task + ("_ood" if ood else ""),
        "split": _normalize_split(task, cfg, split),
        "samples": samples,
        "num_classes": n,
        "mIoU": iou.nanmean().item(),
        "pixel_accuracy": matrix.diag().sum().item()/matrix.sum().item(),
        "per_class_iou": [v.item() if u else None for v,u in zip(iou,union)],
        "confusion_matrix": matrix.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Satellite-Intel checkpoints")
    parser.add_argument("--task", required=True, choices=["classification", "segmentation", "cloud", "multitask"])
    parser.add_argument("--checkpoint", required=True, help="Path to saved model checkpoint (.pt)")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default=None, help="Dataset split (default: valid for GEO-Bench, val for CloudSEN12)")
    parser.add_argument("--ood", action="store_true", help="Evaluate segmentation on OOD dataset (m-SA-crop-type)")
    parser.add_argument("--ood-checkpoint", default=None, help="Optional OOD-probe checkpoint to compute domain_shift_report")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None, help="Optional batch limit for quick smoke evaluation")
    args = parser.parse_args()

    with open(args.config, encoding="utf8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Using device: {device}")
    print(f"Loading checkpoint: {ckpt_path}")
    model, _ = load_checkpoint_model(ckpt_path, cfg, device)

    tasks_to_eval = ["classification", "segmentation", "cloud"] if args.task == "multitask" else [args.task]
    results = []
    in_domain_miou = None

    for t in tasks_to_eval:
        is_ood = args.ood and t == "segmentation"
        res = evaluate_task(
            model=model,
            task=t,
            cfg=cfg,
            device=device,
            split=args.split,
            ood=is_ood,
            batch_size=args.batch_size,
            max_batches=args.max_batches,
        )
        results.append(res)
        if t == "segmentation" and not is_ood:
            in_domain_miou = res["mIoU"]

    print("\n=== EVALUATION RESULTS ===")
    for r in results:
        if r["task"] == "classification":
            print(
                f"[classification | split={r['split']} | n={r['samples']}] "
                f"micro-F1={r['micro_f1']:.4f} | micro-mAP={r['micro_map']:.4f}"
            )
        else:
            print(
                f"[{r['task']} | split={r['split']} | n={r['samples']} | classes={r['num_classes']}] "
                f"mIoU={r['mIoU']:.4f}"
            )

    if args.ood_checkpoint:
        ood_path = Path(args.ood_checkpoint)
        if not ood_path.exists():
            raise FileNotFoundError(f"OOD checkpoint not found: {ood_path}")
        if in_domain_miou is None:
            raise ValueError("--ood-checkpoint requires evaluating in-domain segmentation (--task segmentation or multitask without --ood)")
        ood_model, _ = load_checkpoint_model(ood_path, cfg, device)
        ood_res = evaluate_task(
            model=ood_model,
            task="segmentation",
            cfg=cfg,
            device=device,
            split=args.split,
            ood=True,
            batch_size=args.batch_size,
            max_batches=args.max_batches,
        )
        report = domain_shift_report(in_domain_miou, ood_res["mIoU"], metric_name="mIoU")
        print("\n=== DOMAIN SHIFT REPORT (Benin -> South Africa) ===")
        print(
            f"in_domain={report['in_domain']:.4f} | out_of_domain={report['out_of_domain']:.4f} | "
            f"absolute_gap={report['absolute_gap']:.4f} | relative_gap={report['relative_gap_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
