#!/usr/bin/env python3
"""用 TLPD val 集量測完整 pipeline 的辨識準確率，不需要自己拍照。

TLPD 檔名就是車牌號碼（例如 001HLA(0)(1).jpg），拿來當 ground truth。
val 切分用跟 prepare_dataset.py 相同的 seed 重現，確保測的是 detector
沒訓練過的那 454 張；OCR 從沒訓練過這些圖，數字有意義。

用法（在專案資料夾裡）：
    python evaluate.py            # 測全部 val 454 張
    python evaluate.py --limit 50 # 先測 50 張看速度
    python evaluate.py --weights runs/detect/runs/plate-detector-v2/weights/best.pt
"""
import argparse
import json
import random
import re
from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR
from ultralytics import YOLO

from read_plate import normalize, ocr_plate

ROOT = Path(__file__).parent
WEIGHTS_CANDIDATES = [
    "runs/detect/runs/plate-detector-v2/weights/best.pt",
    "runs/detect/runs/plate-detector/weights/best.pt",
    "runs/plate-detector/weights/best.pt",
]


def val_images():
    """重現 prepare_dataset.py 的切分，回傳 val 的原始圖片路徑。"""
    random.seed(42)
    src = ROOT / "tlpd_raw"
    images = sorted((src / "images").glob("*.jpg"))
    pairs = []
    for img_path in images:
        label_path = src / "labels" / (img_path.stem + ".json")
        if not label_path.exists():
            continue
        ann = json.loads(label_path.read_text(encoding="utf-8"))
        w, h = ann.get("imageWidth"), ann.get("imageHeight")
        boxes = 0
        for shape in ann.get("shapes", []):
            pts = shape["points"]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if min(xs) < max(xs) and min(ys) < max(ys):
                boxes += 1
        if boxes:
            pairs.append(img_path)
    random.shuffle(pairs)
    return pairs[:int(len(pairs) * 0.15)]


def ground_truth(path):
    """檔名括號前就是車牌號碼。"""
    return normalize(path.stem.split("(")[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--weights", default="",
                        help="detector 權重路徑（預設用 plate-detector-v2/best.pt，找不到才退回 v1）")
    args = parser.parse_args()

    if args.weights:
        weights = args.weights if Path(args.weights).exists() else None
        if weights is None:
            print("找不到指定的權重:", args.weights)
            return
    else:
        weights = next((w for w in WEIGHTS_CANDIDATES if Path(w).exists()), None)
        if weights is None:
            print("找不到 best.pt，請先跑 python train.py")
            return
    print("weights:", weights)
    if not (ROOT / "tlpd_raw" / "images").exists():
        print("找不到 tlpd_raw，請先跑 python prepare_dataset.py")
        return

    model = YOLO(weights)
    ocr = RapidOCR()
    paths = val_images()
    if args.limit:
        paths = paths[:args.limit]
    print("測 %d 張 val 圖..." % len(paths))

    n_exact = n_detected = n_chars = n_chars_ok = 0
    failures = []
    for path in paths:
        gt = ground_truth(path)
        img = cv2.imread(str(path))
        results = model.predict(img, conf=0.4, verbose=False)[0]
        if len(results.boxes) == 0:
            failures.append((path.name, gt, "沒抓到框"))
            continue
        n_detected += 1
        # 取 confidence 最高的一個框
        box = max(results.boxes, key=lambda b: float(b.conf[0]))
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        mx = int((x2 - x1) * 0.08)
        my = int((y2 - y1) * 0.08)
        crop = img[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx]
        raw, _score, corrected, _candidates = ocr_plate(ocr, crop)
        pred = normalize(corrected)
        n_chars += len(gt)
        n_chars_ok += sum(1 for a, b in zip(pred, gt) if a == b)
        if pred == gt:
            n_exact += 1
        else:
            failures.append((path.name, gt, raw or "OCR 空"))

    n = len(paths)
    print("\n=== 結果（%d 張）===" % n)
    print("detector 抓到框 : %d/%d (%.1f%%)" % (n_detected, n, 100 * n_detected / n))
    print("整牌完全正確    : %d/%d (%.1f%%)" % (n_exact, n, 100 * n_exact / n))
    print("字元準確率      : %.1f%%" % (100 * n_chars_ok / max(1, n_chars)))
    print("\n失敗案例（前 30 筆）：檔名 | 正確 | OCR 原始")
    for name, gt, raw in failures[:30]:
        print("  %s | %s | %s" % (name, gt, raw))
    if len(failures) > 30:
        print("  ...共 %d 筆失敗" % len(failures))


if __name__ == "__main__":
    main()
