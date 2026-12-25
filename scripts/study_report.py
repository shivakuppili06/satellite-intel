"""Render local results, including partial runs, without inventing missing scores."""
import csv
import json
import os
from pathlib import Path


def render(root):
    root = Path(root)
    os.environ.setdefault("MPLCONFIGDIR", str((root.parent / "mpl").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    names = {"segmentation_segmentation_only": "Segmentation",
             "seg_cls": "+ Classification", "seg_cloud": "+ Cloud masking",
             "multitask": "All three tasks"}
    rows = {}
    for source in names:
        for suffix in ("", "_bn"):
            p = root / f"{source}_best_ood_probe{suffix}.json"
            if p.is_file():
                rows[source, suffix] = json.loads(p.read_text())
    drift = {}
    if (root / "feature_shift.csv").exists():
        with (root / "feature_shift.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = Path(row["checkpoint"]).stem.removesuffix("_best")
                drift[key, row["stage"]] = float(row["mean_drift"])

    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 612), ylim=(792, 0))
    ax.axis("off")
    ink, green = "#16344a", "#006d63"

    def text(x, y, value, size=10, bold=False, color=ink):
        ax.text(x, y, value, fontsize=size, va="top", color=color,
                fontweight="bold" if bold else "normal", linespacing=1.5)

    def stripe(y):
        ax.add_patch(Rectangle((32,y-5),548,22,color="#edf5f6",lw=0))

    text(36, 28, "SATELLITE INTEL    /    FOUR-MODEL COMPARISON     /     SEED 42", 10, True, green)
    text(35, 54, "Crop segmentation across countries", 22, True)
    text(36, 94, f"{len(rows)} evaluations saved    /    {len(drift)} feature comparisons saved", 11, True, green)
    text(36, 123, "Each model trains on Benin imagery for 50 epochs. A frozen encoder and a new output layer\nare then used to adapt the decoder to South Africa for 15 epochs. SA denotes South Africa.")
    text(36, 173, "Validation and transfer scores", 15, True)
    baseline = rows.get(("segmentation_segmentation_only",""))
    fp32 = baseline and baseline.get("precision") == "FP32"
    if fp32:
        names["segmentation_segmentation_only"] = "Baseline (FP32 transfer)"
    for x, title in zip([36,181,281,378,477], ["Training tasks","Benin mIoU","SA mIoU","SA accuracy","SA mIoU (BN)"]):
        text(x,208,title,9,True,green)
    for i,(key,name) in enumerate(names.items()):
        y = 233+i*24
        if i%2 == 0:
            stripe(y)
        text(36,y,name,9)
        for x, suffix, split, metric in [(181,"","benin_valid","mIoU"),(281,"","sa_test","mIoU"),
                                         (378,"","sa_test","pixel_accuracy"),(477,"_bn","sa_test","mIoU")]:
            value = rows.get((key,suffix),{}).get(split,{}).get(metric)
            text(x,y,"—" if value is None else f"{value:.2%}")
    note = ("All source models trained with mixed precision (AMP). The first baseline transfer run returned NaN\n"
            "in epoch 1. Both baseline probes and both countries’ evaluations then used FP32 for that row.\n"
            "Other rows used AMP. Precision may affect the gaps. One failure cannot establish the cause.")
    if rows.get(("multitask", "_bn"), {}).get("precision") == "FP32":
        note = ("Source models used mixed precision. After numerical instability, both segmentation-only probes and\n"
                "the recalibrated multitask probe used FP32 for South Africa transfer and evaluation. Other probes\n"
                "used mixed precision. Precision may affect comparisons.")
    if fp32:
        text(36, 329, note, 9)
    text(36, 375, "BN indicates batch normalization recalibration on target training tiles before decoder fine-tuning.", 9)
    cloud = rows.get(("seg_cloud",""))
    if baseline and cloud:
        delta = 100*(cloud["sa_test"]["mIoU"]-baseline["sa_test"]["mIoU"])
        summary = f"SA test mIoU difference, cloud model minus baseline (standard transfer)   {delta:+.2f} points"
    else:
        summary = "The cloud-masking effect awaits both South Africa test results."
    text(36,397,summary,10,True,green)
    lines = ["# Benin to South Africa transfer", "", summary, "",
             "| Source | Benin validation mIoU | South Africa test mIoU | Test pixel accuracy | Recalibrated test mIoU |",
             "|---|---:|---:|---:|---:|"]
    for key, name in names.items():
        base = rows.get((key, ""), {})
        recal = rows.get((key, "_bn"), {})
        values = [base.get("benin_valid", {}).get("mIoU"),
                  base.get("sa_test", {}).get("mIoU"),
                  base.get("sa_test", {}).get("pixel_accuracy"),
                  recal.get("sa_test", {}).get("mIoU")]
        values = ["Pending" if v is None else f"{v:.2%}" for v in values]
        lines.append("| " + " | ".join([name, *values]) + " |")
    if fp32:
        lines.extend(["", "**Evaluation precision.** " + note.replace("\n"," ")])
    lines.extend(["", "Training used the downloaded CloudSEN12+ `val` split. Held-out cloud accuracy is unknown."])
    lines.extend(["", "Each source includes segmentation. Compare scores within each column.",
                  "Benin and South Africa have different target classes.", ""])
    if not drift and (root/"orientation.json").exists():
        values = json.loads((root/"orientation.json").read_text())
        text(36,433,"Why this study preserves image orientation",15,True)
        text(36,463,"The earlier Benin model was tested on the same 32 validation images. Predictions were aligned\nwith the original labels before scoring. This small diagnostic is separate from the transfer study.",9)
        for i,(key,label) in enumerate([("original","Original"),("horizontal","Horizontal flip"),("rotation","90° rotation")]):
            y=515+i*30
            text(36,y,label)
            ax.add_patch(Rectangle((156,y),360*values[key],11,color=green,lw=0))
            text(515,y,f"{values[key]:.2%}",10,True)
        text(36,609,"Bars show pixel accuracy. Full feature comparisons will replace this pilot after training.",9)
    else:
        text(36,433,"Feature differences between countries",15,True)
        text(36,463,"Values measure relative differences in mean activations. A smaller difference alone does not\nestablish better segmentation. The CSV also records variance differences and sample counts.",9)
        for j in range(4):
            text(181+j*99,506,f"Stage {j+1}",9,True,green)
        for i,(key,name) in enumerate(names.items()):
            y=532+24*i
            if i%2==0:
                stripe(y)
            text(36,y,name,9)
            for j in range(4):
                value=drift.get((key,f"layer{j+1}"))
                text(181+j*99,y,"—" if value is None else f"{value:.4f}")
    if len(drift) == 16 and all((name,"") in rows for name in names):
        order = sorted(names, key=lambda k: drift[k,"layer4"])
        ranking = sorted(names, key=lambda k: -rows[k,""]["sa_test"]["mIoU"])
        if order == ranking and all(sorted(names,key=lambda k: drift[k,layer]) != ranking for layer in ('layer1','layer2','layer3')):
            text(36,629,"Stage 4 drift ranked standard transfer correctly here. The early layers did not. Four models limit inference.",8,True,green)
            lines += ["Lower layer-4 drift tracked higher standard transfer mIoU in this four-model comparison."]
            for key in order:
                lines.append(f"- {names[key]} had {drift[key,'layer4']:.4f} drift and {rows[key,'']['sa_test']['mIoU']:.2%} test mIoU.")
            if min(names,key=lambda k: drift[k,"layer1"]) != ranking[0]:
                lines.append("The lowest first-layer drift did not identify the best transfer model.")
    lines += ["", "Future work includes RGB modelling, ONNX and INT8, independent cloud evaluation and improved transfer."]
    (root / "study-results.md").write_text("\n".join(lines),encoding="utf8")
    evaluation = root / "evaluation.txt"
    if evaluation.is_file():
        text(36,646,"Three-task evaluation",14,True)
        text(36,670,evaluation.read_text(encoding="utf8").strip(),9)
        text(36,722,"Training used the downloaded CloudSEN12+ val split. Held-out cloud accuracy is unknown.",9)
        text(36,743,"Compare within each country. The label sets differ. This page covers seed 42 only.",9,True,green)
    else:
        text(36,646,"How to read the results",14,True)
        text(36,677,"Compare models within each country. The two countries use different label sets.\n"
             "Training used the downloaded CloudSEN12+ val split. Held-out cloud accuracy is unknown.\n"
             "Repeat this single-seed study before drawing broader conclusions.",10)
    text(36,763,"Future work includes RGB models, ONNX/INT8, independent cloud testing and improved transfer.",8)
    target = root / "transfer-study.pdf"
    tmp = root / "transfer-study.next.pdf"
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(tmp) as pdf:
        if root.name == "matched" and (root.parent/"seed_summary.csv").exists() and (root/"loss_audit.csv").exists():
            with (root.parent/"seed_summary.csv").open(newline="") as f:
                stats = list(csv.DictReader(f))
            with (root/"loss_audit.csv").open(newline="") as f:
                audit = list(csv.DictReader(f))
            if len(stats)==2 and len(audit)==4:
                replication_page(pdf, root, stats, audit)
        pdf.savefig(fig)
    try:
        tmp.replace(target)
    except PermissionError:
        print(f"Report in use. New version saved as {tmp}")
    plt.close(fig)


def replication_page(pdf, root, stats, audit):
    import matplotlib.pyplot as plt
    from textwrap import fill
    from statistics import stdev
    fig = plt.figure(figsize=(8.5,11))
    def line(x,y,msg,size=10,bold=False,green=False):
        fig.text(x/612,1-y/792,msg,fontsize=size,weight="bold" if bold else "normal",
                 color="#006d63" if green else "#16344a",va="top",linespacing=1.45)

    with (root.parent/"seed_results.csv").open(newline="") as f:
        scores = {(r["model"],r["seed"]):float(r["sa_pct"]) for r in csv.DictReader(f)}
    pair,base="seg_cls","segmentation_segmentation_only"
    delta=[scores[pair,k]-scores[base,k] for k in ("42","43")]
    line(36,30,"SATELLITE INTEL    /    STANDARD TRANSFER    /    SEEDS 42 AND 43",10,True,True)
    line(36,60,"Crop segmentation across two seeds",21,True)
    line(36,105,"A preliminary lead across two seeds" if min(delta)>0 else "Results varied by seed",16,True,True)
    line(36,138,fill(f"On the South Africa test set, the classification pair scored {delta[0]:+.2f} points versus the baseline at seed 42 and {delta[1]:+.2f} at seed 43. The paired difference averaged {sum(delta)/2:+.2f} percentage points with a sample SD of {stdev(delta):.2f} points.",94))
    def row(y,cols,positions,bold=False):
        for x,v in zip(positions,cols):
            line(x,y,v,9,bold,bold)
    x=[36,202,271,341,454]
    row(205,["Source","SA 42","SA 43","SA mean ± SD","Benin mean ± SD"],x,True)
    for i,r in enumerate(stats):
        m=r["model"]
        row(230+i*23,["With classification (AMP)" if m==pair else "Baseline (FP32 transfer)",
            *[f"{scores[m,k]:.2f}%" for k in ("42","43")],
            *[f"{float(r[k+'_mean']):.2f} ± {float(r[k+'_sample_sd']):.2f}%" for k in ("sa","benin")]],x)
    line(36,281,fill("The baseline used FP32 after numerical instability. The classification pair used mixed precision. This difference may affect the ranking. SD is the sample standard deviation. Two runs cannot establish statistical significance.",106),9)
    line(36,342,"Benin training and validation scores diverged",15,True)
    line(36,372,"Seed 42    /    1,350 training tiles and 400 validation tiles    /    FP32 evaluation",10,True,True)
    x=[36,202,285,370,448,525]
    row(408,["Checkpoint","Train loss","Valid loss","Train IoU","Valid IoU","Gap (pp)"],x,True)
    for i,m in enumerate((base,"multitask")):
        a={r["split"]:r for r in audit if r["source"]==m}
        v=[float(a[k]["miou"]) for k in ("train","valid")]
        row(433+i*23,["Baseline (FP32 transfer)" if i==0 else "All three tasks",
            *[f"{float(a[k]['cross_entropy']):.4f}" for k in ("train","valid")],
            *[f"{n:.2%}" for n in v],f"{100*(v[0]-v[1]):.2f}"],x)
    line(36,490,fill("The baseline achieved near-perfect training mIoU. The three-task model had the larger training-to-validation gap in mIoU and the larger increase in pixel cross-entropy. Both patterns are consistent with overfitting.",94))
    line(36,574,fill("The audit covered the baseline and the three-task model only. It cannot determine whether the classification pair overfit, prove memorization, or quantify how much the small training set contributed to the baseline's Benin advantage.",94))
    line(36,659,"What the comparison supports",14,True)
    line(36,690,fill("The classification pair led twice, but its margin narrowed to under one point. Two seeds and different numerical precision leave the robustness of that lead unresolved. Only seed 42 covered the three-task and recalibrated comparisons.",95))
    line(36,757,"Evidence    /    seed_results.csv    •    seed_summary.csv    •    loss_audit.csv",9,True,True)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    render(sys.argv[1])
