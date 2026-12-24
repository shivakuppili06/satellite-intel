"""API integration tests on a temporary database."""
import io
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image

from webapp import server


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        db = patch.object(server, "DB", Path(temp.name) / "scenes.db")
        db.start()
        cls.addClassCleanup(db.stop)
        server.initialize(seed=False)
        http = server.ThreadingHTTPServer(("127.0.0.1",0),server.Handler)
        threading.Thread(target=http.serve_forever,daemon=True).start()
        cls.port = http.server_port
        cls.addClassCleanup(http.server_close)
        cls.addClassCleanup(http.shutdown)

    def call(self, path, status=200, body=None, headers=None):
        conn = HTTPConnection("127.0.0.1",self.port,timeout=120)
        try:
            conn.request("GET" if body is None else "POST",path,body,headers or {})
            res = conn.getresponse()
            data = res.read()
            self.assertEqual(res.status,status,data[:200])
            return json.loads(data) if res.getheader("Content-Type")=="application/json" else data
        finally:
            conn.close()

    def test_validation(self):
        invalid = io.BytesIO()
        tifffile.imwrite(invalid, np.ones((256,256,3), dtype="uint8"), photometric="rgb")
        with patch.object(server, "predict", side_effect=AssertionError):
            error = self.call("/api/scenes",422,invalid.getvalue(),{"Content-Type":"image/tiff"})
            self.assertIn("four bands",error["error"])
        self.call("/api/scenes",415,b"bad")
        self.call("/api/scenes",422,b"bad",{"Content-Type":"image/tiff"})
        self.call("/api/scenes",403,b"bad",{"Origin":"https://example.org"})
        self.call("/api/scenes/../../server.py",404)

    def test_rgb(self):
        for fmt in ("JPEG", "PNG"):
            buf = io.BytesIO()
            Image.new("RGB", (3000, 1500), "green").save(buf, fmt)
            headers = {"Content-Type": "image/" + fmt.lower()}
            self.call("/api/scenes", 422, b"bad", headers)
            with patch.object(server, "predict", side_effect=AssertionError):
                key = self.call("/api/scenes", 201, buf.getvalue(), headers)["id"]
            scene = self.call("/api/scenes")["scenes"][0]
            self.assertEqual(scene["greenPixels"], [0, 2048 * 1024])
            path = "/api/scenes/" + key + "/"
            self.assertEqual(self.call(path+"source"), buf.getvalue())
            for layer in ("rgb", "mask"):
                self.assertEqual(Image.open(io.BytesIO(self.call(path+layer))).size, (2048, 1024))
            for layer in ("labels", "ndvi"):
                self.call(path+layer, 404)

    def test_unseen(self):
        folder = server.ROOT/"data/raw/geobench/segmentation_v1.0/m-cashew-plant"
        if not (folder/"default_partition.json").exists():
            self.skipTest("Local Benin dataset unavailable")
        import h5py
        splits = json.loads((folder/"default_partition.json").read_text())
        for sample in splits["test"][:2]:
            self.assertNotIn(sample, splits["train"] + splits["valid"])
            with h5py.File(folder/(sample+".hdf5")) as file:
                bands = [next(k for k in file if k.startswith(b)) for b in ("02 ","03 ","04 ","08 ")]
                tile = np.stack([file[k][:] for k in bands], axis=-1)
            buf = io.BytesIO()
            tifffile.imwrite(buf,tile,photometric="minisblack",planarconfig="contig")
            raw=buf.getvalue()
            key = self.call("/api/scenes",201,raw,{"Content-Type":"image/tiff"})["id"]
            scene = self.call("/api/scenes")["scenes"][0]
            self.assertEqual(scene["id"], key)
            self.assertEqual(sum(scene["classes"]),65536)
            self.assertTrue(0 <= scene["confidence"] <= 1)
            self.assertEqual(len(scene["classification"]),43)
            self.assertEqual(sum(scene["cloud"]),65536)

    def test_roundtrip(self):
        buffer = io.BytesIO()
        tile = np.zeros((256,256,4),dtype="uint16")
        tile[:]=[500,700,1000,3000]
        tifffile.imwrite(buffer,tile,photometric="minisblack",planarconfig="contig")
        headers={"Content-Type":"image/tiff","X-Name":"test%20tile"}
        raw=buffer.getvalue()
        key=self.call("/api/scenes",201,raw,headers)["id"]
        scene=self.call("/api/scenes")["scenes"][0]
        self.assertEqual(scene["id"],key)
        self.assertEqual(scene["name"],"test tile")
        self.assertAlmostEqual(scene["mean"],0.5,places=5)
        self.assertEqual(scene["vegetation"],[0,0,65536,0,0])
        self.assertEqual(sum(scene["classes"]),65536)
        self.assertEqual(scene["modelId"], "multitask")
        self.assertEqual(len(scene["classification"]),43)
        self.assertEqual(sum(scene["cloud"]),65536)
        path="/api/scenes/"+key+"/"
        for model in server.MODELS:
            query = "?model=" + model
            pred = self.call(path+"prediction"+query)
            self.assertEqual(pred["modelId"], model)
            self.assertTrue(0 <= pred["confidence"] <= 1)
            self.assertEqual("classification" in pred, model in ("multitask","seg_cls"))
            self.assertEqual("cloud" in pred, model in ("multitask","seg_cloud"))
            if "cloud" in pred:
                self.assertTrue(0 <= pred["cloudConfidence"] <= 1)
            self.call(path+"cloud"+query, 200 if "cloud" in pred else 404)
            self.assertEqual(sum(pred["classes"]),65536)
        self.call(path+"prediction?model=unknown",404)
        self.assertEqual(self.call(path+"source"),raw)
        for layer in ["labels","mask","rgb","ndvi","cloud"]:
            image=Image.open(io.BytesIO(self.call(path+layer)))
            self.assertEqual(image.size,(256,256))
            if layer=="labels":
                self.assertLessEqual(np.asarray(image).max(),6)
