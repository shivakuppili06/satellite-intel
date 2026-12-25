"""Seed 43 only. Compare the two plain transfer probes against seed 42."""
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MODELS = {"seg_cls": ["multitask","--ablation","seg_cls","--steps_per_epoch","675"],
          "segmentation_segmentation_only": ["segmentation","--ablation","segmentation_only"]}


def folder(seed):
    return OUT / ("matched" if seed == 42 else f"seed{seed}")


def summarize():
    rows, stats = [], []
    for model in MODELS:
        values = []
        for seed in (42,43):
            file = folder(seed)/f"{model}_best_ood_probe.json"
            if not file.exists():
                continue
            d = json.loads(file.read_text())
            assert d["seed"] == seed and d["epochs"] == 15 and not d["bn_recal"]
            pair = [100*d[k]["mIoU"] for k in ("benin_valid","sa_test")]
            values.append(pair)
            rows.append([model,seed,False,d.get("precision","AMP"),*pair])
        if len(values)==2:
            stats.append([model,False,2,*[v for col in zip(*values)
                         for v in (statistics.mean(col),statistics.stdev(col))]])
    if len(stats)==2:
        sa = {(row[0],row[1]):row[-1] for row in rows}
        for seed in (42,43):
            score = sa["seg_cls",seed]
            gap = score - sa["segmentation_segmentation_only",seed]
            print(f"Seed {seed} classification {score:.3f}%, gap {gap:+.3f} pp, within 7-12% = {7<=score<=12}")
    for name,header,data in [
        ("seed_results","model seed bn precision benin_pct sa_pct",rows),
        ("seed_summary","model bn n benin_mean benin_sample_sd sa_mean sa_sample_sd",stats)]:
        tmp=OUT/(name+".tmp")
        with tmp.open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(header.split())
            w.writerows(data)
        tmp.replace(OUT/(name+".csv"))


def main():
    os.chdir(ROOT)
    summarize()
    if "--summary" in sys.argv:
        return
    scratch = OUT / "seed43" / "temp"
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ.update(TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch),
                      MPLCONFIGDIR=str(OUT/"mpl"), CUDA_CACHE_PATH=str(scratch/"cuda"))
    os.environ.update(PYTHONPATH=os.pathsep.join(map(str,[OUT/"cuda",ROOT])),
                      SATELLITE_LAPTOP="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    seed=43
    dest=folder(seed)
    dest.mkdir(exist_ok=True)
    cfg=yaml.safe_load((folder(42)/"run.yaml").read_text())
    cfg["project"]["seed"]=seed
    cfg["paths"]["output_dir"]=str(dest.relative_to(ROOT))
    config=dest/"run.yaml"
    if config.exists():
        if yaml.safe_load(config.read_text()) != cfg:
            raise ValueError("Seed configuration changed")
    else:
        config.write_text(yaml.safe_dump(cfg))

    def run(*args):
        cmd=[sys.executable,"-u","scripts/train.py","--config",str(config),"--task",*map(str,args)]
        print(subprocess.list2cmdline(cmd),flush=True)
        subprocess.run(cmd,check=True)

    for model,args in MODELS.items():
        best=dest/"checkpoints"/(model+"_best.pt")
        if (dest/(best.stem+"_ood_probe.json")).exists():
            continue
        if model != "seg_cls" or "--after-classification" not in sys.argv:
            run(*args)
        run("segmentation","--ood","--checkpoint",best,"--epochs","15")
        summarize()
    print("Seed study complete")


if __name__=="__main__":
    main()
