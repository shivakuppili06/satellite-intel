"""Compare channel statistics on unpaired Benin and South Africa validation tiles."""
import argparse
import csv
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import build_eval_dataset, load_checkpoint_model


class Moments:
    def __init__(self):
        self.count = self.total = self.squares = 0

    def update(self, x):
        var, mean = torch.var_mean(x.float(), dim=(0, 2, 3), unbiased=False)
        n = x.numel() // x.size(1)
        self.total = self.total + mean.double() * n
        self.squares = self.squares + (var.double() + mean.double().square()) * n
        self.count += n

    def result(self):
        if not self.count:
            raise ValueError("No activations collected")
        mean = self.total / self.count
        return mean, (self.squares / self.count - mean.square()).clamp_min(0)


@torch.inference_mode()
def measure(encoder, loader, device):
    encoder.eval()
    stats = {f"layer{i}": Moments() for i in range(1, 5)}
    handles = []
    try:
        for name, accumulator in stats.items():
            handles.append(getattr(encoder, name).register_forward_hook(
                lambda module, inputs, output, acc=accumulator: acc.update(output)))
        for images, _ in loader:
            encoder.forward_features(images.to(device))
    finally:
        for handle in handles:
            handle.remove()
    return {name: acc.result() for name, acc in stats.items()}


def compare(source, target):
    # Symmetric relative L2 distances avoid rewarding low activation scales.
    return [float((a - b).norm() / (a.norm() + b.norm()).clamp_min(1e-12))
            for a, b in zip(source, target)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples", type=int, help="Maximum random tiles per country")
    parser.add_argument("--out", type=Path, default=Path("outputs/feature_shift.csv"))
    args = parser.parse_args()
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = []
    seed = cfg["project"]["seed"]
    for ood in (False, True):
        ds = build_eval_dataset("segmentation", cfg, "valid", ood)
        if args.samples:
            order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))
            ds = Subset(ds, order[:args.samples].tolist())
        loaders.append(DataLoader(ds, batch_size=args.batch_size))
    rows = []
    for path in args.checkpoints:
        model, state = load_checkpoint_model(path, cfg, torch.device("cpu"))
        encoder = model.encoder.to(device)
        del model, state
        source, target = (measure(encoder, loader, device) for loader in loaders)
        for stage in source:
            rows.append([str(path), stage, seed, *(len(x.dataset) for x in loaders),
                         *compare(source[stage], target[stage])])
        del encoder
        print(f"Measured {path}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(["checkpoint", "stage", "seed", "benin_n", "sa_n",
                         "mean_drift", "variance_drift"])
        writer.writerows(rows)
    if cfg["training"].get("recover") and args.out.name == "feature_shift.csv":
        from scripts.study_report import render
        render(args.out.parent)


if __name__ == "__main__":
    main()
