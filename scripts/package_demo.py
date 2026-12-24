"""Package only the four source checkpoints and local inference dependencies."""
from pathlib import Path
from zipfile import ZipFile
from importlib.metadata import version

models = ["multitask", "seg_cls", "seg_cloud", "segmentation_segmentation_only"]
outputs = Path("outputs/matched")
files = [outputs/"checkpoints"/(m+"_best.pt") for m in models]
files += [outputs/"results.csv", Path("configs/default.yaml"), Path("scripts/evaluate.py"),Path("LICENSE")]
files += [Path("webapp")/n for n in ("server.py","class_names.json","style.css","app.js","index.html")]
files += list(Path("src").rglob("*.py"))
deps = ("numpy","torch","torchvision","timm","Pillow","scikit-learn","pyyaml","tifffile","tqdm","h5py")
with ZipFile("outputs/satellite-intel-local.zip","w",allowZip64=True) as package:
    for f in files:
        package.write(f,f.as_posix())
    package.writestr("requirements-demo.txt","".join(f"{k}=={version(k)}\n" for k in deps))
    package.writestr("START.txt","""Extract the whole archive. In a clean Python 3.14 virtual environment run
python -m pip install -r requirements-demo.txt
python webapp/server.py
Open http://127.0.0.1:8787/ and upload a 256x256 B2 B3 B4 B8 TIFF.
Dependencies require a network connection at installation. Inference runs locally.
The comparison scores are the seed 42 study. Baseline transfer and recalibrated
multitask transfer used FP32 after instability. Cloud val was used in training.
No uploads, datasets, training logs or optimizer state are included.
""")
with ZipFile("outputs/satellite-intel-local.zip") as package:
    assert package.testzip() is None
    print("Verified",len(package.namelist()),"archive entries")
