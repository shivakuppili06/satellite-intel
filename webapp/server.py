"""Local satellite analysis API. Uploads and masks stay in SQLite."""
import io
import csv
from functools import lru_cache
import json
import re
import sqlite3
import sys
import threading
import uuid
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT / "outputs/cuda").exists():
    sys.path.insert(0, str(ROOT / "outputs/cuda"))

import numpy as np
import tifffile
from PIL import Image, ImageOps

DB = ROOT / "outputs/atlas.sqlite3"
STUDY = ROOT / "outputs/matched"
CHECKPOINTS = STUDY / "checkpoints"
if ROOT.name == "Source-Code" and (ROOT.parent/"Trained-Models").is_dir():
    CHECKPOINTS = ROOT.parent / "Trained-Models"
MODELS = {"multitask": "All Three", "seg_only": "Segmentation Only",
          "seg_cls": "Seg + Classification", "seg_cloud": "Seg + Cloud"}
CLOUD = ["#426de0", "#ebe9ff", "#57b8bc", "#493667"]
WEB = Path(__file__).parent
CLASS_NAMES = json.loads((WEB/"class_names.json").read_text(encoding="utf8"))
LOCK = threading.Lock()
MODEL = None
ACTIVE = None
RGB_COLORS = ["#536378", "#42c781"]
LIMITS = {"image/tiff": 2 << 20, "image/jpeg": 12 << 20, "image/png": 12 << 20}
COLORS = ["#5642a6","#ee9155","#35bdaf","#df6384","#e7c54b","#426de0","#99d764"]
GREEN = ["#b37748","#eac568","#b4d868","#48af75","#116653"]


def scores():
    path = STUDY / "results.csv"
    result = {}
    if path.exists():
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                entry = result.setdefault(row["regime"], {})
                if row["bn_recal"] == "False":
                    entry["benin"] = float(row["benin_valid_mIoU"])
                    entry["sa"] = float(row["sa_test_mIoU"])
                else:
                    entry["bn"] = float(row["sa_test_mIoU"])
    return result


def predict(data, model):
    global MODEL, ACTIVE
    import torch
    if MODEL is None or ACTIVE != model:
        import yaml
        from scripts.evaluate import load_checkpoint_model
        torch.set_num_threads(2)
        cfg = yaml.safe_load((ROOT/"configs/default.yaml").read_text(encoding="utf8"))
        stem = "segmentation_segmentation_only" if model == "seg_only" else model
        weights = CHECKPOINTS / (stem + "_best.pt")
        MODEL = ACTIVE = None
        MODEL, state = load_checkpoint_model(weights, cfg, torch.device("cpu"))
        del state
        ACTIVE = model
    with torch.inference_mode():
        x = torch.from_numpy(data.copy())[None]
        features = MODEL.encoder.forward_features(x)
        def decode(head):
            scores, indices = head(features, x.shape[-2:]).softmax(1).max(1)
            return indices[0].numpy().astype("uint8"), scores.mean().item()
        labels, confidence = decode(MODEL.segmentation_head)
        meta = dict(model=MODELS[model], modelId=model, confidence=confidence,
                    classes=np.bincount(labels.ravel(), minlength=7).tolist())
        layers = {"labels": png(labels), "mask": colorize(labels, COLORS)}
        if MODEL.enable_classification:
            meta["classification"] = MODEL.classification_head(features)[0].sigmoid().tolist()
        if MODEL.enable_cloud:
            cloud, meta["cloudConfidence"] = decode(MODEL.cloud_head)
            meta["cloud"] = np.bincount(cloud.ravel(), minlength=4).tolist()
            layers["cloud"] = colorize(cloud, CLOUD)
        return meta, layers


def colorize(labels, colors):
    return png(np.array([list(bytes.fromhex(c[1:])) for c in colors],dtype="uint8")[labels])


@lru_cache(maxsize=24)
def variant(key, model):
    with closing(sqlite3.connect(DB)) as db:
        raw = db.execute("SELECT source FROM scenes WHERE id=?", (key,)).fetchone()
    if not raw or model not in MODELS:
        raise ValueError("Unknown scene or model.")
    return predict(read_tile(raw[0]), model)


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return buffer.getvalue()


def analyze_rgb(raw, name, mime):
    fmt = "JPEG" if mime == "image/jpeg" else "PNG"
    try:
        with Image.open(io.BytesIO(raw), formats=[fmt]) as image:
            if image.width * image.height > 24_000_000 or getattr(image, "is_animated", False):
                raise ValueError
            image = ImageOps.exif_transpose(image)
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            rgba = image.convert("RGBA")
            preview = Image.new("RGB", rgba.size, "white")
            preview.paste(rgba, mask=rgba.getchannel("A"))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a valid still JPG or PNG up to 24 megapixels.") from exc
    red, green, blue = np.asarray(preview, dtype=np.int16).transpose(2, 0, 1)
    labels = (green >= np.maximum(red, blue) + 10).astype("uint8")
    mask = np.array([list(bytes.fromhex(c[1:])) for c in RGB_COLORS], dtype="uint8")[labels]
    meta = dict(mime=mime, width=preview.width, height=preview.height,
                greenPixels=np.bincount(labels.ravel(), minlength=2).tolist())
    return save_scene(name, meta, raw, np.asarray(preview), mask, None, None)


def read_tile(raw):
    try:
        with tifffile.TiffFile(io.BytesIO(raw)) as file:
            page = file.pages[0]
            if (len(file.pages) != 1 or page.shape not in [(4,256,256),(256,256,4)]
                    or page.dtype.kind not in "uf" or page.dtype.itemsize > 4
                    or page.compression != 1 or page.is_tiled):
                raise ValueError
            data = page.asarray().astype("float32")
    except Exception as exc:
        raise ValueError("Use a single uncompressed 256 × 256 TIFF with four bands.") from exc
    if data.shape[-1] == 4:
        data = data.transpose(2,0,1)
    if not np.isfinite(data).all() or data.min()<0 or data.max()>10000 or not data.max():
        raise ValueError("Expected nonempty reflectance values between 0 and 10,000.")
    if data.max() > 1:
        data /= 10000
    return data


def analyze(raw, name, date=None):
    data = read_tile(raw)
    blue,green,red,nir = data
    valid = nir+red > 0
    if not valid.any():
        raise ValueError("Red and near-infrared bands contain no signal.")
    ndvi = np.divide(nir-red, nir+red, out=np.zeros_like(red), where=valid)
    rgb = np.stack([red,green,blue],axis=-1)
    low, high = np.percentile(rgb,[1,99],axis=(0,1))
    rgb = (rgb-low)/np.maximum(high-low,1e-6)
    rgb = (np.clip(rgb*[.95,1,.75]+[.07,.12,.04],0,1)**.85*255).astype("uint8")
    prediction, layers = predict(data, "multitask")
    bins = np.digitize(ndvi,[.2,.4,.6,.8])
    meta = dict(date=date, mean=float(ndvi[valid].mean()), valid=int(valid.sum()),
                **prediction,
                vegetation=np.bincount(bins[valid],minlength=5).tolist())
    vegetation = np.array([list(bytes.fromhex(c[1:])) for c in GREEN],dtype="uint8")[bins]
    vegetation[~valid] = 0
    return save_scene(name, meta, raw, rgb, layers["mask"], vegetation, layers["labels"], layers["cloud"])


def save_scene(name, meta, raw, rgb, mask, vegetation, labels, cloud=None):
    with closing(sqlite3.connect(DB)) as db, db:
        key = uuid.uuid4().hex
        db.execute("INSERT INTO scenes VALUES(?,?,?,?,?,?,?,?)",
                   (key,name,json.dumps(meta),raw,png(rgb),mask if isinstance(mask, bytes) else png(mask),
                    png(vegetation) if vegetation is not None else None,
                    labels))
        if cloud:
            db.execute("INSERT INTO clouds VALUES(?,?)", (key,cloud))
    return key


def initialize(seed=True):
    DB.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS scenes(id TEXT PRIMARY KEY,name TEXT,
            meta TEXT,source BLOB,rgb BLOB,mask BLOB,ndvi BLOB,labels BLOB)""")
        db.execute("CREATE TABLE IF NOT EXISTS clouds(id TEXT PRIMARY KEY, mask BLOB)")
        if not seed or db.execute("SELECT 1 FROM scenes LIMIT 1").fetchone():
            return
    folder = ROOT/"data/raw/geobench/segmentation_v1.0/m-cashew-plant"
    if not (folder/"default_partition.json").exists():
        return
    import h5py
    samples = json.loads((folder/"default_partition.json").read_text())["valid"]
    for i in [340,50,100,30,170,210]:
        sample = samples[i]
        with h5py.File(folder/(sample+".hdf5")) as file:
            bands = [next(k for k in file if k.startswith(b)) for b in ("02 ","03 ","04 ","08 ")]
            data = np.stack([file[k][:] for k in bands],axis=-1)
        buf = io.BytesIO()
        tifffile.imwrite(buf,data,photometric="minisblack",planarconfig="contig")
        analyze(buf.getvalue(), "Benin · Tile "+sample.split("_")[-1], bands[0].split("_")[-1])
        print("Ready",sample,flush=True)


class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime="application/json", code=200):
        if mime == "application/json":
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        files = {"/":("index.html","text/html; charset=utf-8"),"/app.js":("app.js","text/javascript; charset=utf-8"),
                 "/style.css":("style.css","text/css")}
        if path in files:
            filename,mime = files[path]
            return self.send((WEB/filename).read_bytes(),mime)
        with closing(sqlite3.connect(DB)) as db:
            if path == "/api/scenes":
                rows = db.execute("SELECT id,name,meta FROM scenes ORDER BY rowid DESC")
                return self.send(dict(scenes=[dict(id=k,name=n,**json.loads(m)) for k,n,m in rows],
                                      classes=COLORS, vegetation=GREEN, greenPixels=RGB_COLORS,
                                      cloud=CLOUD, scores=scores(), models=MODELS, classNames=CLASS_NAMES))
            prediction = re.fullmatch(r"/api/scenes/([0-9a-f]{32})/(prediction|mask|labels|cloud)",path)
            model = parse_qs(urlsplit(self.path).query).get("model", [None])[0]
            if prediction and model is not None:
                key, field = prediction.groups()
                try:
                    with LOCK:
                        meta, layers = variant(key, model)
                except (ValueError, FileNotFoundError):
                    return self.send({"error":"Model or four-band scene unavailable."},code=404)
                if field == "prediction":
                    return self.send(meta)
                if field in layers:
                    return self.send(layers[field],"image/png")
                return self.send({"error":"Layer unavailable."},code=404)
            if prediction and prediction[2] == "cloud":
                row = db.execute("SELECT mask FROM clouds WHERE id=?", (prediction[1],)).fetchone()
                if row:
                    return self.send(row[0],"image/png")
            match = re.fullmatch(r"/api/scenes/([0-9a-f]{32})/(rgb|mask|ndvi|source|labels)",path)
            if match:
                key,field = match.groups()
                row = db.execute(f"SELECT {field},meta FROM scenes WHERE id=?",(key,)).fetchone()
                if row and row[0] is not None:
                    mime = json.loads(row[1]).get("mime", "image/tiff")
                    return self.send(row[0],mime if field=="source" else "image/png")
        self.send({"error":"Scene or file not found."},code=404)

    def do_POST(self):
        if self.path != "/api/scenes":
            return self.send({"error":"Unknown route."},code=404)
        if self.headers.get("Origin") not in (None, "http://127.0.0.1:8787","http://localhost:8787"):
            return self.send({"error":"Invalid origin."},code=403)
        size = self.headers.get("Content-Length","")
        mime = self.headers.get_content_type()
        if mime not in LIMITS:
            return self.send({"error":"Select a TIFF, JPG or PNG."},code=415)
        if not size.isdecimal() or len(size)>8 or not 0<int(size)<=LIMITS[mime]:
            return self.send({"error":"Maximum size is 2 MiB for TIFF or 12 MiB for JPG/PNG."},code=413)
        from urllib.parse import unquote
        name = unquote(self.headers.get("X-Name","Uploaded tile")).strip()[:64]
        self.connection.settimeout(20)
        raw = self.rfile.read(int(size))
        if not LOCK.acquire(False):
            return self.send({"error":"Another tile is being processed. Retry shortly."},code=409)
        try:
            name = name or "Uploaded tile"
            key = analyze(raw,name) if mime=="image/tiff" else analyze_rgb(raw,name,mime)
            self.send({"id":key},code=201)
        except ValueError as exc:
            self.send({"error":str(exc)},code=422)
        except Exception:
            import traceback
            traceback.print_exc()
            self.send({"error":"Analysis failed. Check the local model and server log."},code=500)
        finally:
            LOCK.release()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1",8787),Handler)
    initialize()
    print("http://127.0.0.1:8787",flush=True)
    server.serve_forever()
