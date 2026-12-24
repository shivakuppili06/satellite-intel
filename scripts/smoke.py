"""One real update per regime, then a tiny transfer probe. No downloads."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train, evaluate


def tiny(dataset):
    subset = torch.utils.data.Subset(dataset, [0, 1])
    subset.num_classes = getattr(dataset, "num_classes", 4)
    return subset


def main():
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf8"))
    cfg["model"]["pretrained"] = False
    cfg["training"]["num_workers"] = 0
    train.set_seed(cfg["project"]["seed"])
    device = torch.device("cpu")
    torch.set_num_threads(4)
    args = SimpleNamespace(epochs=1, batch_size=1, steps_per_epoch=1,
                           save_all_epochs=False, task="segmentation", ood=False)
    build, evaluate_ds = train.build_dataset, evaluate.build_eval_dataset
    with TemporaryDirectory(dir=".") as tmp, patch.object(
        train, "build_dataset", lambda *a, **kw: tiny(build(*a, **kw))
    ), patch.object(evaluate, "build_eval_dataset", lambda *a, **kw: tiny(evaluate_ds(*a, **kw))):
        cfg["paths"]["output_dir"] = tmp
        args.ablation = "segmentation_only"
        train.run_single_task(args, cfg, device, False)
        for args.ablation in ("seg_cls", "seg_cloud", None):
            train.run_multitask(args, cfg, device, False)
        args.checkpoint = Path(tmp) / "checkpoints/multitask_best.pt"
        args.ood = True
        for args.bn_recal in (False, True):
            train.run_single_task(args, cfg, device, False)
        assert len(list(Path(tmp).glob("*.json"))) == 2
    print("All smoke runs passed")


if __name__ == "__main__":
    main()
