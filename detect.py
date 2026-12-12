#!/usr/bin/env python3
"""用訓練好的 detector 抓車牌：輸出標註圖 + 裁切好的車牌圖（給下一步 OCR 用）。

用法（在 plate-demo 資料夾裡）：
    python detect.py my_photo.jpg          # 單張
    python detect.py photos/               # 整個資料夾
    python detect.py photo.jpg --conf 0.4  # 提高信心門檻

結果在 detect_out/：*_annotated.jpg 是畫好框的原圖，
*_plate0.jpg、*_plate1.jpg 是裁切出來的車牌（四周多留 8% 邊，OCR 比較好讀）。
"""
import argparse
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

# ultralytics 實際輸出在 runs/detect/ 底下（project="runs" 會再疊一層）
CANDIDATES = [
    Path("runs/detect/runs/plate-detector/weights/best.pt"),
    Path("runs/plate-detector/weights/best.pt"),
]

parser = argparse.ArgumentParser()
parser.add_argument("source", help="照片檔案或放照片的資料夾")
parser.add_argument("--weights", default=None, help="best.pt 路徑（預設自動找）")
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()

weights = Path(args.weights) if args.weights else next(
    (p for p in CANDIDATES if p.exists()), None)
if weights is None or not weights.exists():
    raise SystemExit("找不到 best.pt，先跑完 python train.py，或用 --weights 指定路徑")

src = Path(args.source)
images = sorted(p for p in (src.iterdir() if src.is_dir() else [src])
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
if not images:
    raise SystemExit("沒有可讀的圖片（支援 jpg/png/bmp/webp）")

out = Path("detect_out")
out.mkdir(exist_ok=True)
model = YOLO(str(weights))

for img_path in images:
    result = model.predict(str(img_path), conf=args.conf, verbose=False)[0]
    result.save(filename=str(out / (img_path.stem + "_annotated.jpg")))
    boxes = result.boxes
    print("%s: %d plate(s)" % (img_path.name, len(boxes)))
    with Image.open(img_path) as im:
        w, h = im.size
        for i, box in enumerate(boxes):
            x0, y0, x1, y1 = (float(v) for v in box.xyxy[0])
            pad_x, pad_y = (x1 - x0) * 0.08, (y1 - y0) * 0.08
            crop = im.crop((max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y)),
                            min(w, int(x1 + pad_x)), min(h, int(y1 + pad_y))))
            crop_path = out / ("%s_plate%d.jpg" % (img_path.stem, i))
            crop.save(crop_path, quality=95)
            print("  plate%d conf=%.3f -> %s (%dx%d)"
                  % (i, float(box.conf[0]), crop_path, crop.width, crop.height))

print("done, output in detect_out/")
