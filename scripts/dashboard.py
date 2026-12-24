"""Read-only, localhost training monitor. Run with python scripts/dashboard.py."""
import re
import json
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs"


def read(name, limit=None):
    try:
        with (ROOT / name).open("rb") as stream:
            if limit:
                stream.seek(max(0, stream.seek(0, 2) - limit))
            return stream.read().decode("utf8", errors="replace")
    except FileNotFoundError:
        return ""


def training_metrics(log):
    colors = {"total": ("Total", "#56e4be"), "seg": ("Segmentation", "#81baff"),
              "cloud": ("Cloud", "#ffcb70"), "cls": ("Classification", "#f6a3dc")}
    panels = []
    runs = {}
    for block in re.split(r"(?m)^.*?scripts/train\.py ", log)[1:]:
        if not block.strip():
            continue
        command = block.splitlines()[0]
        label = re.search(r"--ablation (\w+)", command)
        name = label[1] if label else "multitask"
        if "--ood" in command:
            source = re.search(r"--checkpoint (\S+)", command)
            name = Path(source[1]).stem if source else "Source"
            name += " · South Africa" + (" · BN recalibration" if "--bn-recal" in command else "")
        # A checkpoint restart appends another command to the same study log.
        rows = runs.setdefault(name, {})
        for epoch, values in re.findall(r"(?m)^Epoch (\d+)(?: \[\w+\])?: (.+)$", block):
            row = {k: float(v) for k,v in re.findall(r"(\w+)=(\d+\.\d+)\b", values.replace("avg_loss=", "total="))}
            if "total" in row:
                rows[int(epoch)] = row
    for name, rows in reversed(runs.items()):
        title = escape(name.replace("_"," "))
        if not rows:
            panels.append(f"<section><h2>{title}</h2>Waiting for the first completed epoch.</section>")
            continue
        epochs = sorted(rows)
        last = rows[epochs[-1]]
        keys = [k for k in colors if k in last]
        ceiling = max(.001, max(r["total"] for r in rows.values()) * 1.06)
        chart = [f'<path d="M65 {20+i*48}h795"/><text x="4" y="{25+i*48}">{ceiling*(4-i)/4:.3f}</text>' for i in range(5)]
        stats = []
        for key in keys:
            label, color = colors[key]
            stats.append(f'<div>{label}<br><b style="color:{color}">{last[key]:.4f}</b></div>')
            points = []
            for i,e in enumerate(epochs):
                if key not in rows[e]:
                    continue
                val = rows[e][key]
                x = 74 + 775*i/max(1,len(epochs)-1)
                y = 212 - 192*val/ceiling
                points.append(f"{x},{y}")
                chart.append(f'<circle style="fill:{color}" cx="{x}" cy="{y}" r="4"><title>Epoch {e} · {label} {val:.4f}</title></circle>')
                if key == "total" and (i % ((len(epochs)+9)//10) == 0 or i == len(epochs)-1):
                    chart.append(f'<text x="{x}" y="237" text-anchor="middle">{e}</text>')
            chart.insert(5, f'<polyline style="stroke:{color}" points="{" ".join(points)}"/>')
        best = min(epochs,key=lambda e: rows[e]["total"])
        first = rows[epochs[0]]["total"]
        change = f' · {last["total"]/first-1:+.1%} since epoch {epochs[0]}' if first and len(rows)>1 else ""
        head = "".join(f"<th>{colors[k][0]}</th>" for k in keys)
        history = "".join(f"<tr><td>{e}</td>" + "".join(f"<td>{rows[e][k]:.4f}</td>" if k in rows[e] else "<td>—</td>" for k in keys) + "</tr>" for e in reversed(epochs))
        panels.append(f'''<section><h2>{title} · Training loss</h2>
        <div class="stats"><div>Epoch<br><b>{epochs[-1]}</b></div>{"".join(stats)}</div>
        <p>Lowest total {rows[best]["total"]:.4f} at epoch {best}{change}</p>
        <svg viewBox="0 0 880 266" role="img" aria-label="Training loss by epoch">{"".join(chart)}<text x="425" y="260">Epoch</text></svg>
        <details><summary>Epoch history</summary><table style="width:100%;text-align:left"><tr><th>Epoch</th>{head}</tr>{history}</table></details></section>''')
    return "".join(panels)


def page():
    log = read("training.log")
    tail = read("progress.log", 8192).splitlines()
    latest = next((line for line in reversed(tail) if line.strip()), "Waiting for training")
    runs = re.split(r"(?m)^.*?scripts[/\\]train\.py ", log)[1:]
    cards = []
    recovery = ROOT / "comparison/recovery/metrics.json"
    if recovery.exists() and recovery.stat().st_mtime >= (ROOT / "training.log").stat().st_mtime:
        try:
            rows = json.loads(recovery.read_text())
        except json.JSONDecodeError:
            return '<meta http-equiv="refresh" content="2">Updating metrics…'
        last = rows[-1]
        best = max(rows, key=lambda row: row["miou"])
        done = last["epoch"] >= 50 or last["epoch"] - best["epoch"] >= 4
        latest = f'{"Complete" if done else "Last validated"} · Epoch {last["epoch"]} of 50 · {last["epoch"]*2}%| of scheduled epochs'
        runs[-1] += "".join(f'\nEpoch {r["epoch"]}: avg_loss={r["train_loss"]}' for r in rows[1:])
        current = last["epoch"] + 1
        resume = read("resume26.log", 8192)
        if not done and f"Training {current} " in resume:
            steps = re.findall(rf"(?m)^{current} (\d+) ([\d.]+)", resume)
            latest = f"Epoch {current} of 50 · {last['epoch']*2}%| validated"
            if steps:
                batch, loss = steps[-1]
                latest += f" · Last reported batch {batch}/675 · Mean loss {float(loss):.4f}"
        points = []
        for i, row in enumerate(rows):
            x = 58 + 770*i/max(1,len(rows)-1)
            y = 215 - 190*row["miou"]
            points.append((x,y,row))
        line = " ".join(f"{x},{y}" for x,y,_ in points)
        marks = "".join(f'<circle cx="{x}" cy="{y}" r="5"><title>Epoch {r["epoch"]} · {r["miou"]:.2%}</title></circle><text x="{x}" y="238" text-anchor="middle">{r["epoch"]}</text>' for x,y,r in points)
        grid = "".join(f'<path d="M50 {215-i*47.5}h800"/><text y="{220-i*47.5}">{i*25}%</text>' for i in range(5))
        cards.append(f'<section><h2 style="text-transform:none">Validation mIoU · {last["miou"]:.2%}</h2><svg viewBox="0 0 870 265" role="img" aria-label="Validation mIoU by epoch">{grid}<polyline points="{line}"/>{marks}<text x="425" y="260">Epoch</text></svg></section>')
        def accuracy(row):
            return f'{row["pixel_accuracy"]:.2%}' if "pixel_accuracy" in row else "—"
        dots = "".join(f'<circle style="fill:#ffcb70" cx="{x}" cy="{215-190*r["pixel_accuracy"]}" r="5"><title>Epoch {r["epoch"]} · Pixel accuracy {accuracy(r)}</title></circle>' for x,_,r in points if "pixel_accuracy" in r)
        labels = "".join(f'<text x="{x}" y="238" text-anchor="middle">{r["epoch"]}</text>' for x,_,r in points)
        cards.insert(0, f'''<section><h2>Validation pixel accuracy &middot; {accuracy(last)}</h2>
        At best mIoU (epoch {best["epoch"]}) <b>{accuracy(best)}</b>
        <svg viewBox="0 0 870 265" role="img" aria-label="Pixel accuracy by epoch">
        {grid}{dots}{labels}<text x="425" y="260">Epoch</text></svg>
        Only measured epochs are shown.</section>''')
        table = "".join(f'<tr><td>{r["epoch"]}</td><td>{r["train_loss"]:.4f}</td><td>{r["valid_loss"]:.4f}</td><td>{r["miou"]:.2%}</td><td>{accuracy(r)}</td></tr>' for r in reversed(rows))
        cards.append(f"""<section><h2>Segmentation validation</h2>
        Best mIoU <b>{best["miou"]:.2%}</b> Epoch {best["epoch"]}
        <p>Early stopping after 4 epochs without improvement · {last["epoch"]-best["epoch"]} of 4</p>
        <table style="width:100%;text-align:left"><tr><th>Epoch</th><th>Train loss</th><th>Valid loss</th><th>mIoU</th><th>Pixel accuracy</th></tr>{table}</table></section>""")
    for run in reversed(runs):
        command = run.splitlines()[0]
        label = re.search(r"--ablation (\w+)", command) or re.search(r"--task (\w+)", command)
        name = label[1] if label else "Training"
        if "--ood" in command:
            name = Path(command.split("--checkpoint ")[-1].split()[0]).stem + " / SA transfer"
            if "--bn-recal" in command:
                name += " + BN"
        values = [(int(e), float(v)) for e, v in re.findall(
            r"Epoch (\d+).*?: (?:avg_loss|total)=([0-9.]+)", run)]
        if not values:
            cards.append(f"<section><h2>{escape(name)}</h2>Waiting for first epoch</section>")
            continue
        low = min(v for _, v in values)
        high = max(v for _, v in values)
        pad = max((high-low)*.15, .001)
        upper, lower = high+pad, max(0, low-pad)
        points, marks = [], []
        for i, (epoch, val) in enumerate(values):
            x = 77 + i*766/max(1,len(values)-1)
            y = 22 + 200*(upper-val)/(upper-lower)
            points.append(f"{x},{y}")
            marks.append(f'<circle cx="{x}" cy="{y}" r="5"><title>Epoch {epoch} | Loss {val:.4f}</title></circle>')
            if i % max(1,(len(values)+9)//10) == 0:
                marks.append(f'<text x="{x}" y="250" text-anchor="middle">{epoch}</text>')
        grid = "".join(f'<path d="M70 {22+i*50}h790"/><text x="2" y="{27+i*50}">{upper-i*(upper-lower)/4:.4f}</text>' for i in range(5))
        scores = re.findall(r"\[OOD Probe Result.*?mIoU=([\d.]+)", run)
        score = f" · South Africa test mIoU {scores[-1]}" if scores else ""
        cards.append(f"""<section><h2>{escape(name.replace('_',' '))}</h2>
        <div class="stats">Epoch <b>{values[-1][0]}</b> Latest loss <b>{values[-1][1]:.4f}</b>
        Lowest loss <b>{low:.4f}</b>{score}</div>
        <svg viewBox="0 0 880 265" role="img" aria-label="Training loss by epoch">{grid}
        <polyline points="{' '.join(points)}"/>{''.join(marks)}</svg>
        <center>Epoch · hover over a point for its loss</center></section>""")
    fine = read("finetune.log").splitlines()
    if fine:
        results = json.loads(read("comparison/finetune/metrics.json") or "[]")
        if not results:
            results = [dict(max(json.loads(recovery.read_text()), key=lambda r:r["miou"]), epoch=0)]
        latest = f"Fine-tuning · {len(results)-1} of 8 epochs validated"
        batch = re.fullmatch(r"(\d+) (\d+) ([\d.]+)",fine[-1])
        if batch:
            latest += f" · Epoch {batch[1]} · Batch {batch[2]}/675 · Mean loss {float(batch[3]):.4f}"
        elif fine[-1].startswith("Complete"):
            latest += " · Complete"
        if "Traceback" in read("finetune.err"):
            latest += " · Error in finetune.err"
        entries = "".join(f'<tr><td>{r["epoch"] or "Baseline"}</td><td>{r["pixel_accuracy"]:.2%}</td><td><progress max="1" value="{r["pixel_accuracy"]}"></progress></td><td>{r["miou"]:.2%}</td></tr>' for r in reversed(results))
        cards.insert(0, f'''<section><h2>Fine-tuning · Validation</h2>
        <table style="width:100%;text-align:left"><tr><th>Epoch</th><th>Pixel accuracy</th><th>Target &gt;95%</th><th>mIoU</th></tr>{entries}</table></section>
        <h2>Previous run · Epochs 1–32</h2>''')
    if (ROOT / "matched/run.yaml").exists():
        matched = read("matched.log")
        commands = [s for s in matched.splitlines() if "scripts/" in s and ".py --config" in s]
        status = read("matched_progress.log", 4096).splitlines()
        latest = status[-1] if status else "Starting"
        batch = re.search(r"Epoch (\d+/\d+).*?(\d+)%\|[^|]*\|\s*(\d+/\d+) \[([^<]+)<([^,]+),\s*([^\]]+)", latest)
        if batch:
            latest = f"Epoch {batch[1]} · Batch {batch[3]} · {batch[2]}%| · {batch[6]} · Epoch time left {batch[5]}"
        if (ROOT / "matched/feature_shift.csv").exists():
            latest = "Feature analysis saved"
        completed = sorted((ROOT/"matched").glob("*_ood_probe*.json"))
        results = []
        for path in completed:
            try:
                result = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            name = path.stem.split("_best_ood")[0] + " (" + result.get("precision","AMP") + ")"
            bn = "yes" if result["bn_recal"] else "no"
            sa = result["sa_test"]
            results.append(f'<tr><td>{escape(name)}</td><td>{bn}</td><td>{sa["pixel_accuracy"]:.2%}</td><td>{sa["mIoU"]:.2%}</td></tr>')
        command = escape(commands[-1].split("scripts/")[-1]) if commands else ""
        cards.insert(0, f'''<section><h2>South Africa transfer · {len(results)} of 8 evaluations</h2>
        <code>{command}</code><p>Four training setups, each evaluated with and without batch normalization recalibration.</p>
        <table style="width:100%;text-align:left"><tr><th>Source</th><th>Recalibrated</th><th>Pixel accuracy</th><th>mIoU</th></tr>
        {"".join(results)}</table></section><h2>Earlier Benin experiments</h2>''')
        cards.insert(0, training_metrics(matched))
    seed_log = read("seed_study.log")
    if seed_log:
        command = next((s for s in reversed(seed_log.splitlines()) if "scripts/train.py" in s), "")
        tail = read("seed_progress.log", 4096).splitlines()
        latest = "Seed study complete" if "Seed study complete" in seed_log else (tail[-1] if tail else "Starting")
        done = sum(len(list((ROOT/f"seed{seed}").glob("*_ood_probe*.json"))) for seed in (43,44))
        cards.insert(0, f"<section><h2>Seeds 43 and 44 · {done}/8 transfer results</h2><code>{escape(command)}</code><p>Baseline transfer uses FP32 after instability. Classification transfer uses mixed precision.</p></section>")
    progress = re.search(r"(\d+)%\|", latest)
    bar = f'<progress max="100" value="{progress[1]}"></progress>' if progress else ""
    return f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=10>
    <meta name=viewport content="width=device-width, initial-scale=1"><title>Satellite Intel | Training</title>
    <style>
    body{{background:#0a1420;color:#a8becf;font:16px system-ui;margin:4vw auto;width:min(92%,960px)}}
    h1,h2,b{{color:#f6faff}}h2{{text-transform:capitalize;margin-top:0}}
    section{{background:#112234;border:1px solid #294359;border-radius:16px;margin:22px 0;padding:24px}}
    b{{font-size:1.45em;margin-right:20px}}.stats{{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}}
    svg{{width:100%;margin-top:24px}}path{{stroke:#31475c}}text{{fill:#abc1d6;font:14px monospace}}
    circle{{fill:#56e4be}}circle:hover{{fill:white;r:8px}}polyline{{fill:none;stroke:#56e4be;stroke-width:3}}
    progress{{width:100%;accent-color:#56e4be}}code{{overflow-wrap:anywhere;color:#56e4be}}
    </style> SATELLITE INTEL &nbsp; / &nbsp; LOCAL MONITOR
    <h1>Training progress</h1><code>{escape(latest.replace('%|','%'))}</code>{bar}
    <p>Refreshes every 10 seconds. Loss updates after each completed epoch.</p>
    {''.join(cards)}<p>Training loss measures fit to training data. Compare transfer results using test mIoU.</p>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        data = page().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
