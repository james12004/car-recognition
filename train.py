#!/usr/bin/env python3
"""訓練 YOLO 車牌 detector：YOLO11n fine-tune，TLPD 資料集。

用法（在專案資料夾裡）：
    python train.py            # 完整訓練 50 epochs
    python train.py --epochs 3 # smoke test
"""
import argparse
import sys

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model", default="yolo11n.pt")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = 0
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("警告：torch 抓不到 GPU（%s），會用 CPU 訓，非常慢。" % torch.__version__)
        print("請先裝 CUDA 版 torch 再跑，指令見 README。")
        if input("還是要用 CPU 繼續嗎？(y/N) ").strip().lower() != "y":
            sys.exit(1)
        device = "cpu"

    model = YOLO(args.model)  # COCO pretrained，自動下載
    model.train(
        data="dataset/data.yaml",
        device=device,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=15,          # 15 epochs 沒進步就 early stop
        project="runs",
        name="plate-detector",
        exist_ok=True,
    )
    metrics = model.val()
    print("mAP@0.5     :", round(float(metrics.box.map50), 4))
    print("mAP@0.5:0.95:", round(float(metrics.box.map), 4))
    print("precision   :", round(float(metrics.box.mp), 4))
    print("recall      :", round(float(metrics.box.mr), 4))
    print("best weights: runs/detect/runs/plate-detector/weights/best.pt")


if __name__ == "__main__":
    main()
