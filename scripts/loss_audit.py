"""Evaluate fixed seed-42 checkpoints in FP32 eval mode on both full splits."""
import csv
from pathlib import Path
import sys
import torch
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import build_eval_dataset, load_checkpoint_model


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    root = Path("outputs/matched")
    config = yaml.safe_load((root/"run.yaml").read_text())
    path = root/"loss_audit.csv"
    done = set()
    if path.exists() and path.stat().st_size:
        with path.open(newline="") as previous:
            for row in csv.DictReader(previous):
                if not row["miou"]:
                    raise ValueError("Incomplete audit row. Inspect before resuming.")
                done.add((row["source"],row["split"]))
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if not f.tell():
            writer.writerow(["source","split","tiles","cross_entropy","miou"])
        for name in ("segmentation_segmentation_only","multitask"):
            model, state = load_checkpoint_model(root/"checkpoints"/(name+"_best.pt"),config,torch.device("cpu"))
            del state
            for split in ("valid","train"):
                if (name,split) in done:
                    continue
                ds = build_eval_dataset("segmentation",config,split)
                counts = torch.zeros(49,dtype=torch.int64)
                loss = 0.
                for i,(x,y) in enumerate(torch.utils.data.DataLoader(ds,batch_size=2)):
                    logits = model(x,task="segmentation")
                    loss += torch.nn.functional.cross_entropy(logits,y,reduction="sum").item()
                    counts += torch.bincount((7*y+logits.argmax(1)).flatten(),minlength=49)
                    if i%100==0:
                        print(name,split,i)
                m=counts.reshape(7,7)
                iou=m.diag().double()/(m.sum(0)+m.sum(1)-m.diag())
                row=[name,split,len(ds),loss/counts.sum().item(),iou.nanmean().item()]
                print(row)
                writer.writerow(row)
                f.flush()
            del model


if __name__=="__main__":
    main()
