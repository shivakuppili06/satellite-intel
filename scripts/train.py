"""
Generic training entry point. Select task via --task
{classification, segmentation, cloud, multitask}.

Usage:
    # Single-task runs (with optional --ablation to disable unused heads)
    python scripts/train.py --task classification --config configs/default.yaml
    python scripts/train.py --task segmentation --ablation segmentation_only --config configs/default.yaml
    python scripts/train.py --task cloud --config configs/default.yaml

    # Joint multi-task training (shared encoder updated by all 3 losses every step)
    python scripts/train.py --task multitask --config configs/default.yaml

    # Frozen-encoder OOD transfer probe (Benin/multitask encoder -> 10-class South Africa)
    python scripts/train.py --task segmentation --ood \
        --checkpoint outputs/checkpoints/multitask_epoch50.pt \
        --config configs/default.yaml
"""
import argparse
import random
import sys
import os
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate import evaluate_task, load_checkpoint_model
from src.datasets import (
    CloudSEN12Dataset,
    GeoBenchClassificationDataset,
    GeoBenchSegmentationDataset,
)
from src.models import MultiTaskSatelliteNet
from src.utils.metrics import domain_shift_report

TASKS = ["classification", "segmentation", "cloud", "multitask"]


def build_dataset(task: str, cfg: dict, split: str, ood: bool = False):
    geobench_dir = cfg["data"]["geobench_dir"]

    if task == "classification":
        d = cfg["data"]["classification"]
        return GeoBenchClassificationDataset(
            geobench_dir=geobench_dir,
            dataset_name=d["dataset_name"],
            benchmark_subdir=d["benchmark_subdir"],
            split=split,
            band_names=d.get("bands"),
        )
    elif task == "segmentation":
        d = cfg["data"]["segmentation"]
        # cross-hemisphere domain-shift design: train on Benin, probe OOD on South Africa
        dataset_name = d["test_dataset_name"] if ood else d["train_dataset_name"]
        return GeoBenchSegmentationDataset(
            geobench_dir=geobench_dir,
            dataset_name=dataset_name,
            benchmark_subdir=d["benchmark_subdir"],
            split=split,
            band_names=d.get("bands"),
        )
    elif task == "cloud":
        d = cfg["data"]["cloud"]
        # NOTE: by default, download_cloudsen12.py only pulls the "val"
        # split (the full train split alone is tens of GB). Until you
        # explicitly download more splits with --splits train, cloud
        # training runs against "val" regardless of the split argument.
        return CloudSEN12Dataset(processed_path=d["raw_path"], split=d.get("available_split", "val"))
    else:
        raise ValueError(f"Unknown task: {task}")


def build_loader(
    task: str,
    cfg: dict,
    split: str = "train",
    ood: bool = False,
    batch_size: Optional[int] = None,
) -> DataLoader:
    ds = build_dataset(task, cfg, split=split, ood=ood)
    return DataLoader(
        ds,
        batch_size=batch_size or cfg["training"]["batch_size"],
        shuffle=(split == "train"),
        num_workers=cfg["training"]["num_workers"],
        drop_last=(split == "train" and len(ds) >= (batch_size or cfg["training"]["batch_size"])),
    )


def cycle(loader: DataLoader):
    """Infinite iterator over a loader so shorter task datasets repeat to keep
    pace with the largest dataset within a joint multitask epoch."""
    while True:
        for batch in loader:
            yield batch


def make_grad_scaler(device: torch.device, enabled: bool):
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def build_optimizer_and_scheduler(params, cfg: dict, epochs: int):
    optimizer = torch.optim.AdamW(
        params,
        # float() cast guards against PyYAML parsing bare scientific
        # notation ("3e-4") as a string instead of a float.
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    return optimizer, scheduler


def joint_batches(iters, steps, prefetch):
    # A single producer preserves the sampling order across task loaders.
    def fetch():
        return {key: next(stream) for key, stream in iters.items()}

    if not prefetch:
        for _ in range(steps):
            yield fetch()
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(fetch)
        for i in range(steps):
            batch = pending.result()
            if i + 1 < steps:
                pending = pool.submit(fetch)
            yield batch


class LaptopPacing:
    """Leave GPU and CPU time for interactive applications between updates."""
    def __init__(self, fast=False):
        self.fast = fast
        self.last_step = time.monotonic()
        self.enabled = os.getenv("SATELLITE_LAPTOP") == "1" and torch.cuda.is_available()
        self.next_check = 0
        self.delay = 0.17

    def step(self):
        if not self.enabled:
            return
        torch.cuda.synchronize()
        if time.monotonic() >= self.next_check:
            self.next_check = time.monotonic() + (10 if self.fast else 30)
            try:
                temp = int(subprocess.check_output(
                    ["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu",
                     "--format=csv,noheader,nounits"], timeout=4))
                if self.fast and temp < 73:
                    self.delay = max(0, temp - 70) * 0.03
                elif temp < 73:
                    self.delay = 0.060 if temp < 71 else 0.11
                elif temp < 74:
                    self.delay = 0.17
                else:
                    self.delay = 0.55 if temp < 79 else 1.2
                print(f"Laptop pacing: GPU {temp} C, {self.delay}s between updates")
            except (OSError, ValueError, subprocess.SubprocessError):
                self.delay = 0.55
        delay = self.delay
        if self.fast:
            delay = max(delay, self.last_step + 0.25 - time.monotonic())
        if delay:
            time.sleep(delay)
        self.last_step = time.monotonic()


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def training_epochs(cfg, name, epochs, model, optimizer, scheduler, scaler):
    """Recreate loaders from the epoch seed on a managed restart."""
    managed = cfg["training"].get("recover", False)
    path = Path(cfg["paths"]["output_dir"]) / "checkpoints" / (name + "_resume.pt")
    start, best = 0, float("inf")
    objects = (model, optimizer, scheduler, scaler)
    if managed and path.exists():
        data = torch.load(path, map_location="cpu", weights_only=True)
        for obj, state in zip(objects, data["states"]):
            obj.load_state_dict(state)
        start, best = data["finished"], data["best"]
        del data
        print(f"Restored {name} after epoch {start}")
    for epoch in range(start, epochs):
        if managed:
            set_seed(cfg["project"]["seed"] + epoch)
        progress = [best]
        yield epoch, progress
        best = progress[0]
        if managed:
            atomic_save(dict(states=[obj.state_dict() for obj in objects],
                             finished=epoch+1, best=best), path)


def save_checkpoints(
    model: nn.Module,
    ckpt_dir: Path,
    run_name: str,
    epoch_loss: float,
    best_loss: float,
    epoch: int,
    save_all_epochs: bool = False,
) -> float:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    if not np.isfinite(epoch_loss):
        raise ValueError(f"Nonfinite loss in {run_name}")
    atomic_save(state, ckpt_dir / f"{run_name}_latest.pt")
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        atomic_save(state, ckpt_dir / f"{run_name}_best.pt")
    if save_all_epochs:
        torch.save(state, ckpt_dir / f"{run_name}_epoch{epoch + 1}.pt")
    return best_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint_for_ood(model, ckpt_path, device, num_classes_ood):
    """
    Load a trained checkpoint into `model` for --ood evaluation/adaptation.

    Handles:
      - raw state_dict checkpoints (current format) and falls back to
        wrapped {"model_state_dict": ...} / {"state_dict": ...} if saved later.
      - class-count mismatch on segmentation_head.final (Benin=7 vs
        South Africa=10): that layer is dropped and re-initialized.
      - freezes the encoder for fair single-task-vs-multitask comparison.
    """
    raw = torch.load(ckpt_path, map_location=device, weights_only=True)

    if isinstance(raw, dict) and "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
    elif isinstance(raw, dict) and "state_dict" in raw:
        state_dict = raw["state_dict"]
    else:
        state_dict = raw

    model_sd = model.state_dict()
    skipped = []
    filtered = {}
    for k, v in state_dict.items():
        if k not in model_sd:
            skipped.append((k, "not in current model"))
            continue
        if model_sd[k].shape != v.shape:
            skipped.append((k, f"shape mismatch: ckpt {tuple(v.shape)} vs model {tuple(model_sd[k].shape)}"))
            continue
        filtered[k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=False)

    if any(not key.startswith("segmentation_head.final.") for key in missing):
        raise ValueError(f"Incomplete encoder or decoder in {ckpt_path}: {missing}")

    print(f"[ood-load] {ckpt_path}")
    print(f"  loaded: {len(filtered)} tensors")
    print(f"  skipped (shape/key mismatch): {len(skipped)}")
    for k, reason in skipped:
        print(f"    - {k}: {reason}")
    print(f"  missing from checkpoint (will be freshly initialized): {len(missing)}")
    for k in missing:
        print(f"    - {k}")
    if unexpected:
        print(f"  unexpected keys ignored: {unexpected}")

    final_layer = model.segmentation_head.final
    assert final_layer.out_channels == num_classes_ood, (
        f"model.segmentation_head.final has {final_layer.out_channels} "
        f"out_channels, expected {num_classes_ood} for this OOD dataset. "
        "Build the model with num_classes_ood before calling this function."
    )
    if any(k.startswith("segmentation_head.final") for k, _ in skipped):
        nn.init.kaiming_normal_(final_layer.weight, nonlinearity="relu")
        if final_layer.bias is not None:
            nn.init.zeros_(final_layer.bias)
        print("  segmentation_head.final re-initialized for new class count")

    for p in model.encoder.parameters():
        p.requires_grad = False

    diagnostics = {
        "loaded": len(filtered),
        "skipped": skipped,
        "missing": missing,
        "unexpected": unexpected,
    }
    return model, diagnostics


@torch.no_grad()
def recalibrate_encoder(encoder, dataset, batch_size, device):
    """Update only BN statistics, without consuming the training shuffle RNG."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        generator=torch.Generator().manual_seed(0))
    encoder.eval()
    for module in encoder.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.train()
    try:
        for images, _ in tqdm(loader, desc="Target train BN recalibration"):
            encoder.forward_features(images.to(device))
    finally:
        encoder.eval()


def set_encoder_eval(model) -> None:
    """Keep encoder BatchNorm running stats frozen after model.train()."""
    model.encoder.eval()


def run_multitask(args, cfg: dict, device: torch.device, use_amp: bool):
    batch_size = args.batch_size or cfg["training"]["batch_size"]
    epochs = args.epochs or cfg["training"]["epochs"]
    ckpt_dir = Path(cfg["paths"]["output_dir"]) / "checkpoints"

    enable_cls = args.ablation in (None, "seg_cls")
    enable_seg = args.ablation in (None, "seg_cls", "seg_cloud")
    enable_cloud = args.ablation in (None, "seg_cloud")

    active_loaders = {}
    if enable_cls:
        active_loaders["cls"] = build_loader("classification", cfg, split="train", batch_size=batch_size)
    if enable_seg:
        active_loaders["seg"] = build_loader("segmentation", cfg, split="train", batch_size=batch_size)
    if enable_cloud:
        active_loaders["cloud"] = build_loader("cloud", cfg, split="train", batch_size=batch_size)

    channel_counts = {k: l.dataset[0][0].shape[0] for k, l in active_loaders.items()}
    if len(set(channel_counts.values())) != 1:
        raise ValueError(
            f"Channel count mismatch across active multitask datasets: {channel_counts}. "
            f"Align bands in configs/default.yaml."
        )
    in_channels = next(iter(channel_counts.values()))

    steps_per_epoch = args.steps_per_epoch or max(len(l) for l in active_loaders.values())
    iters = {k: cycle(l) for k, l in active_loaders.items()}

    num_cls = active_loaders["cls"].dataset.num_classes if enable_cls else cfg["data"]["classification"]["num_classes"]
    num_seg = active_loaders["seg"].dataset.num_classes if enable_seg else 7
    num_cloud = cfg["data"]["cloud"]["num_classes"]

    model = MultiTaskSatelliteNet(
        encoder_name=cfg["model"]["encoder"],
        pretrained=cfg["model"]["pretrained"],
        in_channels=in_channels,
        num_classification_classes=num_cls,
        num_segmentation_classes=num_seg,
        num_cloud_classes=num_cloud,
        enable_classification=enable_cls,
        enable_segmentation=enable_seg,
        enable_cloud=enable_cloud,
    ).to(device)

    fast = (os.getenv("SATELLITE_FAST") == "1" and device.type == "cuda"
            and not cfg["training"]["num_workers"])
    if fast:
        print("CUDA nonblocking transfers and one-batch prefetch enabled")
    cls_criterion = nn.BCEWithLogitsLoss()
    seg_criterion = nn.CrossEntropyLoss()
    cloud_criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = build_optimizer_and_scheduler(model.parameters(), cfg, epochs)
    scaler = make_grad_scaler(device, enabled=use_amp)

    run_name = args.ablation if args.ablation else "multitask"
    pacing = LaptopPacing(fast)
    for epoch, progress in training_epochs(cfg, run_name, epochs, model, optimizer, scheduler, scaler):
        best_loss = progress[0]
        if cfg["training"].get("recover"):
            iters = {k: cycle(loader) for k, loader in active_loaders.items()}
        model.train()
        running = {"cls": 0.0, "seg": 0.0, "cloud": 0.0, "total": 0.0}
        batches = joint_batches(iters, steps_per_epoch, fast)
        for batch in tqdm(batches, total=steps_per_epoch, desc=f"Epoch {epoch + 1}/{epochs} ({run_name})"):
            optimizer.zero_grad(set_to_none=True)
            inputs = {
                key: (images.to(device, non_blocking=fast),
                      targets.to(device, non_blocking=fast))
                for key, (images, targets) in batch.items()
            }
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = torch.tensor(0.0, device=device)
                if enable_cls:
                    cls_images, cls_targets = inputs["cls"]
                    loss_cls = cls_criterion(model(cls_images, task="classification"), cls_targets)
                    loss = loss + loss_cls
                    running["cls"] += loss_cls.detach().double()
                if enable_seg:
                    seg_images, seg_targets = inputs["seg"]
                    loss_seg = seg_criterion(model(seg_images, task="segmentation"), seg_targets)
                    loss = loss + loss_seg
                    running["seg"] += loss_seg.detach().double()
                if enable_cloud:
                    cloud_images, cloud_targets = inputs["cloud"]
                    loss_cloud = cloud_criterion(model(cloud_images, task="cloud"), cloud_targets)
                    loss = loss + loss_cloud
                    running["cloud"] += loss_cloud.detach().double()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running["total"] += loss.detach().double()
            pacing.step()

        scheduler.step()
        avg_loss = running["total"].item() / steps_per_epoch
        parts = [f"total={avg_loss:.4f}"]
        for k in ("cls", "seg", "cloud"):
            if k in active_loaders:
                parts.append(f"{k}={running[k] / steps_per_epoch:.4f}")
        print(f"Epoch {epoch + 1} [{run_name}]: " + " ".join(parts))
        progress[0] = save_checkpoints(
            model, ckpt_dir, run_name, avg_loss, best_loss, epoch, args.save_all_epochs
        )

    print(f"Training complete ({run_name}). Best checkpoint: {ckpt_dir / f'{run_name}_best.pt'}")


def run_single_task(args, cfg: dict, device: torch.device, use_amp: bool):
    batch_size = args.batch_size or cfg["training"]["batch_size"]
    ckpt_dir = Path(cfg["paths"]["output_dir"]) / "checkpoints"

    if args.ood and args.task != "segmentation":
        raise ValueError("--ood is only supported with --task segmentation")
    if args.ood and not args.checkpoint:
        raise ValueError(
            "--ood requires --checkpoint <path> (e.g. outputs/checkpoints/multitask_epoch50.pt) "
            "for frozen-encoder transfer evaluation on m-SA-crop-type."
        )

    train_loader = build_loader(
        args.task, cfg, split="train", ood=args.ood, batch_size=batch_size
    )
    train_ds = train_loader.dataset
    in_channels = train_ds[0][0].shape[0]

    if args.ood:
        epochs = args.epochs or 15
        ckpt_path = Path(args.checkpoint)
        if ckpt_path.stem == "segmentation_segmentation_only_best":
            # The baseline probe produced NaN in epoch one under FP16.
            # Keep both baseline arms and their evaluations in FP32.
            use_amp = False
            cfg = {**cfg, "training": {**cfg["training"], "mixed_precision": False}}
            print("Baseline transfer and evaluation using FP32 after FP16 instability")
        elif (args.bn_recal and ckpt_path.stem == "multitask_best"
              and os.getenv("SATELLITE_MULTITASK_BN_FP32") == "1"):
            use_amp = False
            cfg = {**cfg, "training": {**cfg["training"], "mixed_precision": False}}
            print("Multitask BN transfer and evaluation using FP32 after nonfinite loss")
        model = MultiTaskSatelliteNet(
            encoder_name=cfg["model"]["encoder"],
            pretrained=False,
            in_channels=in_channels,
            num_segmentation_classes=train_ds.num_classes,
            enable_classification=False,
            enable_segmentation=True,
            enable_cloud=False,
        ).to(device)
        model, _ = load_checkpoint_for_ood(
            model, ckpt_path, device, num_classes_ood=train_ds.num_classes
        )
        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
        run_name = f"{ckpt_path.stem}_ood_probe"
        if args.bn_recal:
            recalibrate_encoder(model.encoder, train_ds, batch_size, device)
            run_name += "_bn"
        print(
            f"Frozen-encoder OOD probe: loaded checkpoint from {ckpt_path}, "
            f"training 10-class head on {cfg['data']['segmentation']['test_dataset_name']} for {epochs} epochs"
        )
    else:
        epochs = args.epochs or cfg["training"]["epochs"]
        cls_ds_probe = build_dataset("classification", cfg, split="train")
        seg_ds_probe = build_dataset("segmentation", cfg, split="train")
        num_cls_classes = cls_ds_probe.num_classes
        num_seg_classes = seg_ds_probe.num_classes
        num_cloud_classes = cfg["data"]["cloud"]["num_classes"]

        if args.ablation is not None:
            enable_classification = args.ablation == "classification_only"
            enable_segmentation = args.ablation == "segmentation_only"
            enable_cloud = args.ablation == "cloud_only"
        else:
            enable_classification = True
            enable_segmentation = True
            enable_cloud = True

        model = MultiTaskSatelliteNet(
            encoder_name=cfg["model"]["encoder"],
            pretrained=cfg["model"]["pretrained"],
            in_channels=in_channels,
            num_classification_classes=train_ds.num_classes if args.task == "classification" else num_cls_classes,
            num_segmentation_classes=train_ds.num_classes if args.task == "segmentation" else num_seg_classes,
            num_cloud_classes=num_cloud_classes,
            enable_classification=enable_classification,
            enable_segmentation=enable_segmentation,
            enable_cloud=enable_cloud,
        ).to(device)
        trainable_params = model.parameters()
        run_name = f"{args.task}_{args.ablation}" if args.ablation else args.task

    criterion = nn.BCEWithLogitsLoss() if args.task == "classification" else nn.CrossEntropyLoss()
    pacing = LaptopPacing()
    optimizer, scheduler = build_optimizer_and_scheduler(trainable_params, cfg, epochs)
    scaler = make_grad_scaler(device, enabled=use_amp)

    for epoch, progress in training_epochs(cfg, run_name, epochs, model, optimizer, scheduler, scaler):
        best_loss = progress[0]
        model.train()
        if args.ood:
            # Keep frozen encoder BatchNorm running stats fixed during OOD probe
            set_encoder_eval(model)

        running_loss = 0.0
        steps = 0
        for step, (images, targets) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")):
            if args.steps_per_epoch is not None and step >= args.steps_per_epoch:
                break
            images, targets = images.to(device), targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images, task=args.task)
                loss = criterion(outputs, targets)

            batch_loss = loss.item()
            if not np.isfinite(batch_loss):
                raise ValueError(f"Nonfinite loss in {run_name}, epoch {epoch+1}, batch {step+1}")
            if args.ood and args.bn_recal and (step == 0 or (step+1) % 250 == 0):
                print(f"{run_name} epoch {epoch+1} batch {step+1} loss={batch_loss:.5f}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += batch_loss
            pacing.step()
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(1, steps)
        print(f"Epoch {epoch + 1}: avg_loss={avg_loss:.4f}")
        progress[0] = save_checkpoints(
            model, ckpt_dir, run_name, avg_loss, best_loss, epoch, args.save_all_epochs
        )

    best_ckpt = ckpt_dir / f"{run_name}_best.pt"
    print(f"Training complete. Best checkpoint: {best_ckpt}")

    if args.ood:
        best_model, _ = load_checkpoint_model(best_ckpt, cfg, device)
        ood_res = evaluate_task(
            model=best_model,
            task="segmentation",
            cfg=cfg,
            device=device,
            split="test",
            ood=True,
            batch_size=batch_size,
        )
        print(f"\n[OOD Probe Result | m-SA-crop-type test] mIoU={ood_res['mIoU']:.4f}")

        del best_model, model, optimizer, scheduler
        src_model, state = load_checkpoint_model(Path(args.checkpoint), cfg, device)
        if "segmentation_head.final.weight" in state:
            in_res = evaluate_task(
                model=src_model,
                task="segmentation",
                cfg=cfg,
                device=device,
                split="valid",
                ood=False,
                batch_size=batch_size,
            )
            import json
            results = {"source": str(ckpt_path), "bn_recal": args.bn_recal,
                       "precision": "AMP" if use_amp else "FP32",
                       "epochs": epochs, "seed": cfg["project"]["seed"],
                       "benin_valid": in_res, "sa_test": ood_res}
            output = ckpt_dir.parent / f"{run_name}.json"
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=2), encoding="utf8")
            tmp.replace(output)
            if cfg["training"].get("recover"):
                from scripts.study_report import render
                render(output.parent)
            report = domain_shift_report(in_res["mIoU"], ood_res["mIoU"], metric_name="mIoU")
            print(
                f"[Domain Shift Report] in_domain(Benin)={report['in_domain']:.4f} | "
                f"ood(South Africa)={report['out_of_domain']:.4f} | "
                f"gap={report['absolute_gap']:.4f} ({report['relative_gap_pct']:.2f}%)"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--ood", action="store_true",
        help="For segmentation: run frozen-encoder transfer probe on held-out cross-hemisphere dataset (requires --checkpoint)",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Source checkpoint (.pt) whose encoder is frozen for --ood transfer evaluation",
    )
    parser.add_argument(
        "--ablation", default=None,
        choices=["segmentation_only", "classification_only", "cloud_only", "seg_cls", "seg_cloud"],
        help=(
            "Single-task or pairwise ablation: use segmentation_only / classification_only / "
            "cloud_only with --task <matching>, or seg_cls / seg_cloud with --task multitask."
        ),
    )
    parser.add_argument(
        "--bn-recal", action="store_true",
        help="During --ood probe evaluation, run 1 unlabeled no_grad pass over m-SA-crop-type to recalibrate encoder BN stats before decoder training.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs (default: 15 for --ood probe)")
    parser.add_argument("--batch-size", type=int, default=None, help="Override config batch_size")
    parser.add_argument(
        "--steps_per_epoch", type=int, default=None,
        help="Cap update steps per epoch (defaults to full loader length)",
    )
    parser.add_argument(
        "--save-all-epochs", action="store_true",
        help="Also save <run_name>_epoch<N>.pt every epoch instead of only _best.pt and _latest.pt",
    )
    args = parser.parse_args()
    if args.bn_recal and not args.ood:
        parser.error("--bn-recal requires --ood")
    if args.ood and args.task != "segmentation":
        parser.error("--ood requires --task segmentation")

    if args.ablation in ("segmentation_only", "classification_only", "cloud_only") and args.task == "multitask":
        raise ValueError(f"--ablation {args.ablation} is for single-task runs; use --ablation seg_cls or seg_cloud with --task multitask")
    if args.ablation in ("seg_cls", "seg_cloud") and args.task != "multitask":
        raise ValueError(f"--ablation {args.ablation} requires --task multitask")

    with open(args.config, encoding="utf8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("project", {}).get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"].get("mixed_precision", False)) and device.type == "cuda"
    print(f"Using device: {device} | AMP(fp16): {use_amp} | seed: {seed}")

    if args.task == "multitask":
        run_multitask(args, cfg, device, use_amp)
    else:
        run_single_task(args, cfg, device, use_amp)


if __name__ == "__main__":
    main()
