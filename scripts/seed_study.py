"""Resume the two anchor models and both transfer variants per seed."""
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
        for suffix in ("", "_bn"):
            values = []
            for seed in (42,43,44):
                file = folder(seed)/f"{model}_best_ood_probe{suffix}.json"
                if not file.exists():
                    continue
                d = json.loads(file.read_text())
                assert d["seed"] == seed and d["epochs"] == 15 and d["bn_recal"] == bool(suffix)
                pair = [100*d[k]["mIoU"] for k in ("benin_valid","sa_test")]
                values.append(pair)
                rows.append([model,seed,bool(suffix),d.get("precision","AMP"),*pair])
            if len(values)==3:
                stats.append([model,bool(suffix),3,*[v for col in zip(*values)
                             for v in (statistics.mean(col),statistics.stdev(col))]])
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
    os.environ.update(PYTHONPATH=os.pathsep.join(map(str,[OUT/"cuda",ROOT])),
                      SATELLITE_LAPTOP="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    for seed in (43,44):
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
            if not (dest/(best.stem+"_ood_probe.json")).exists():
                run(*args)
            for suffix in ("","_bn"):
                if not (dest/(best.stem+"_ood_probe"+suffix+".json")).exists():
                    run("segmentation","--ood","--checkpoint",best,"--epochs","15",
                        *(["--bn-recal"] if suffix else []))
                    summarize()
    print("Seed study complete")


if __name__=="__main__":
    main()
