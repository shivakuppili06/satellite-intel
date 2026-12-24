"""Plot all three model outputs for one Benin validation tile."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import build_eval_dataset, load_checkpoint_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/multitask_epoch50.pt"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/preview.png"))
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf8"))
    model, _ = load_checkpoint_model(args.checkpoint, cfg, torch.device("cpu"))
    if not (model.enable_classification and model.enable_segmentation and model.enable_cloud):
        parser.error("Choose a three-head multitask checkpoint")
    sample, _ = build_eval_dataset("segmentation", cfg, "valid")[args.index]
    features = model.encoder.forward_features(sample[None])
    scores, indices = model.classification_head(features)[0].sigmoid().topk(5)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    fig.suptitle(f"Benin   /   Validation tile {args.index}      ·      {args.checkpoint.name}", fontsize=15)
    axes[0].imshow((sample[[2, 1, 0]].permute(1, 2, 0) * 3).clamp(0, 1))
    axes[0].set_title("Sentinel-2 RGB")
    axes[0].axis("off")
    for ax, head, title in zip(axes[1:3], [model.segmentation_head, model.cloud_head],
                               ["Crop class ID", "Cloud class ID"]):
        logits = head(features, sample.shape[-2:])
        n = logits.size(1)
        image = ax.imshow(logits[0].argmax(0), cmap=plt.get_cmap("tab10", n),
                          vmin=-0.5, vmax=n - 0.5, interpolation="nearest")
        fig.colorbar(image, ax=ax, ticks=range(n), shrink=0.7)
        ax.set_title(title)
        ax.axis("off")
    ax = axes[-1]
    ax.barh([f"ID {i}" for i in indices.tolist()], scores.numpy(), color="#16776d")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title("Land cover · top 5 scores")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)


if __name__ == "__main__":
    main()
