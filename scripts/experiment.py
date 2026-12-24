"""Run the four matched training regimes in a new output directory."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import build_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", type=Path, default=Path("outputs/comparison"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--bn-recal", action="store_true", help="Also run target BN probes")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--recover", action="store_true", help="Enable epoch recovery in a dedicated directory")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf8"))
    cfg["paths"]["output_dir"] = str(args.out)
    cfg["training"].update(batch_size=args.batch_size, num_workers=0)
    if args.recover:
        cfg["training"]["recover"] = True
    steps = len(build_loader("segmentation", cfg, split="train", batch_size=args.batch_size))
    config = args.out / "run.yaml"
    if not args.dry_run:
        if args.recover and args.out.exists():
            if yaml.safe_load(config.read_text(encoding="utf8")) != cfg:
                parser.error("Recovery requires the same configuration")
        else:
            args.out.mkdir(parents=True, exist_ok=False)
            config.write_text(yaml.safe_dump(cfg), encoding="utf8")

    def run(script, *params):
        cmd = [sys.executable, "-u", f"scripts/{script}.py", "--config", str(config),
               *map(str, params)]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    sources = []
    results = []
    for regime in ("seg_cloud", "seg_cls", "seg_only", "multitask"):
        if regime == "seg_only":
            task = ["segmentation", "--ablation", "segmentation_only"]
            name = "segmentation_segmentation_only"
        else:
            task = ["multitask"]
            if regime != "multitask":
                task.extend(["--ablation", regime])
            name = regime
        if not (args.recover and not args.dry_run and (args.out / f"{name}_best_ood_probe.json").exists()):
            run("train", "--task", *task, "--steps_per_epoch", steps)
        source = args.out / "checkpoints" / f"{name}_best.pt"
        sources.append(source)
        for bn in ([False, True] if args.bn_recal else [False]):
            suffix = "_bn" if bn else ""
            report = args.out / f"{source.stem}_ood_probe{suffix}.json"
            if args.dry_run or not (args.recover and report.exists()):
                run("train", "--task", "segmentation", "--ood", "--checkpoint", source,
                    "--epochs", 15, *(["--bn-recal"] if bn else []))
            if args.dry_run:
                continue
            metrics = json.loads(report.read_text(encoding="utf8"))
            results.append([regime, bn, metrics["benin_valid"]["mIoU"], metrics["sa_test"]["mIoU"]])
            with (args.out / "results.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["regime", "bn_recal", "benin_valid_mIoU", "sa_test_mIoU"])
                writer.writerows(results)
    run("evaluate", "--task", "multitask", "--checkpoint", sources[-1])
    run("feature_shift", *sources, "--batch-size", args.batch_size,
        "--out", args.out / "feature_shift.csv")


if __name__ == "__main__":
    main()
