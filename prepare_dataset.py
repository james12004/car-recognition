#!/usr/bin/env python3
"""下載 TLPD（台灣車牌資料集），LabelMe polygon -> YOLO bbox，切 train/val。"""
import json
import random
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image

ROOT = Path(__file__).parent
random.seed(42)

src = Path(snapshot_download("Wendy3508/TLPD", repo_type="dataset",
                             local_dir=ROOT / "tlpd_raw"))
images = sorted((src / "images").glob("*.jpg"))
print("images:", len(images))

pairs = []
skipped = 0
for img_path in images:
    label_path = src / "labels" / (img_path.stem + ".json")
    if not label_path.exists():
        skipped += 1
        continue
    ann = json.loads(label_path.read_text(encoding="utf-8"))
    w, h = ann.get("imageWidth"), ann.get("imageHeight")
    if not w or not h:
        with Image.open(img_path) as im:
            w, h = im.size
    boxes = []
    for shape in ann.get("shapes", []):
        pts = shape["points"]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, x1 = max(0, min(xs)), min(w, max(xs))
        y0, y1 = max(0, min(ys)), min(h, max(ys))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
        bw, bh = (x1 - x0) / w, (y1 - y0) / h
        boxes.append("0 %.6f %.6f %.6f %.6f" % (cx, cy, bw, bh))
    if boxes:
        pairs.append((img_path, boxes))
    else:
        skipped += 1
print("usable:", len(pairs), "skipped:", skipped)

random.shuffle(pairs)
n_val = int(len(pairs) * 0.15)
splits = {"val": pairs[:n_val], "train": pairs[n_val:]}
out = ROOT / "dataset"
if out.exists():
    shutil.rmtree(out)
for split, items in splits.items():
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for i, (img_path, boxes) in enumerate(items):
        name = "%s_%05d" % (split, i)
        shutil.copy(img_path, out / "images" / split / (name + ".jpg"))
        (out / "labels" / split / (name + ".txt")).write_text(
            "\n".join(boxes) + "\n")
    print(split, len(items))

(out / "data.yaml").write_text(
    "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: plate\n"
    % out.resolve())
print("data.yaml written")
