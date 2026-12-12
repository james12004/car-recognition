# 車牌辨識（學習專案）

台灣車牌辨識練習：YOLO detector 找車牌位置，裁切後接 OCR 讀字，最後用台灣車牌格式校正。

## Pipeline

```
照片 -> YOLO11n detector 框車牌 -> 裁切（外擴 8%）-> 放大 2 倍
     -> RapidOCR 讀字 -> 格式校正（依位置修 O/0、B/8 等混淆字）-> ABC-1234
```

拆成偵測＋辨識兩段是業界標準做法：找位置和讀字是兩個不同性質的問題，
裁切後的車牌佔滿畫面、大小固定，OCR 才好讀。

## 快速開始

環境：Windows、Python 3.11、RTX 3080（10GB）。
注意：專案資料夾路徑不要有中文，ultralytics 讀 data.yaml 路徑會解析錯誤。

1. 安裝（GPU 版 torch 先裝，避免被 ultralytics 拉成 CPU 版）

```
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install ultralytics huggingface_hub pillow opencv-python-headless rapidocr-onnxruntime
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

最後一行要印出帶 `+cu124` 的版本、`True` 和顯卡型號。

2. 下載並整理資料集（TLPD，台灣車牌，MIT 授權；中斷可重跑接續）

```
python prepare_dataset.py
```

3. 訓練 YOLO11n detector（50 epochs，imgsz 640，batch 16，early stop patience 15）

```
python train.py
```

CUDA OOM 時降 batch：`python train.py --batch 8`。
訓練中斷接續：`yolo train resume model=runs/detect/runs/plate-detector/weights/last.pt`
（直接重跑 train.py 會從頭來）。

4. 完整辨識一張照片（框車牌＋讀字）

```
python read_plate.py 照片.jpg
```

標註圖和裁切圖存到 `detect_out/`，終端印 OCR 原始結果與校正後結果。
只想看框不讀字用 `python detect.py 照片.jpg`。

## 多資料集重訓（v2）

只用 TLPD 訓的 detector 在同分布照片上框很緊，但夜間/反光等分布外照片框會太鬆。
v2 把另外兩個資料集合進來重訓：EZCon 台灣車牌（Hugging Face，3,353 張，
polygon 標註；頁面未標示授權，僅供本機學習、勿再散布）和
keremberke 國外車牌 VRP（Hugging Face，8,823 張，COCO bbox）。
下載總量約 440MB，存在 `multi_raw/`，中斷重跑會跳過已下載檔案。

```
python -m pip install pyarrow huggingface_hub
python prepare_multi.py
python train.py --data dataset_multi/data.yaml --name plate-detector-v2
```

合併後預期數量（實際以腳本印出為準，標註異常會跳過）：
train 約 13,536 張（TLPD 2,578 + EZCon 3,017 + VRP 7,941）、
val 454 張（TLPD val 原封不動，重訓前後同一份考卷）、
test_extra 1,218 張（EZCon test + VRP test 留作額外檢查，不參與訓練/val）。
新 run 名稱 `plate-detector-v2` 不會覆蓋舊的 `plate-detector/best.pt`，舊權重保留當對照。

比較程序：訓練完先看 val mAP（同 TLPD val，對照 v1 的 mAP@0.5:0.95 = 0.9599），
再用同樣的實拍照片（尤其夜間那張）檢查框有沒有變緊；
`evaluate.py` 也用同一套跑一次比整牌正確率。
注意 `read_plate.py` / `evaluate.py` 目前仍讀舊 `best.pt` 路徑，
確認 v2 比較好之後再切換過去，不要直接覆蓋舊權重。

## 檔案

- `prepare_dataset.py`：下載 TLPD，LabelMe polygon 轉 YOLO bbox，切 train/val，寫 data.yaml（相對路徑）
- `prepare_multi.py`：TLPD + EZCon + VRP 合併成 `dataset_multi/`（YOLO 格式，val 保留 TLPD val）
- `train.py`：訓練 detector，開跑前檢查 GPU（抓不到會停下警告），跑完印 mAP/precision/recall
- `read_plate.py`：完整 pipeline，detector 裁切 + RapidOCR + 台灣格式校正
- `detect.py`：只框車牌並裁切，不讀字
- `recognize.py` / `make_samples.py`：最初的通用 OCR 範例（合成車牌圖）

資料集、訓練輸出、權重檔不進 repo（見 .gitignore），clone 後跑 prepare + train 重建。

## 原理速記

- **YOLO** 是 single-shot detector：一次 forward 同時輸出所有框的位置和類別。
  YOLO11n 約 2.59M 參數，backbone 抽特徵、neck 融合多尺度、Detect head 在三個尺度輸出框。
  本專案類別只有 `plate` 一類（nc=80 改 nc=1）。
- **Fine-tuning**：從 COCO 預訓練權重出發（transfer learning），底層特徵通用不用重學，
  2,578 張圖就夠把模型調整到只認車牌。
- **Train/val 切分**：val 是模型沒看過的考試，用來監控 overfitting；報告的 mAP 都是 val 數字。
- **訓練迴圈**：1 epoch = 看完全部 train 圖；batch 16 = 一次餵 16 張更新一次權重（162 步/epoch）。
  Loss 分 box（CIoU 位置誤差）、cls（類別）、dfl（框邊界精細分佈）。
  Optimizer AdamW lr=0.002，AMP mixed precision 加速。
- **Augmentation**：mosaic、左右翻轉、HSV、縮放即時生成變體擴增資料；最後 10 epochs 關 mosaic 收尾。
- **Early stopping**：val mAP 連續 15 epochs 沒進步就停；`best.pt` 是 val 最好那個 epoch 的權重，
  不是最後一個，訓過頭的權重不會被選中。
- **指標**：precision = 畫的框多少是真的（誤報）；recall = 真的車牌抓到多少（漏抓）；
  mAP@0.5 = IoU>0.5 算對的 PR 曲線面積；mAP@0.5:0.95 = IoU 門檻 0.5~0.95 逐級加嚴再平均，
  考框畫得多準。
- **Windows 注意**：dataloader workers 用 spawn 啟動會重新 import 主腳本，
  訓練入口必須放在 `if __name__ == "__main__":` guard 裡，否則每個 worker 會重跑一次訓練。

## 進度紀錄

- 2026-12-12：通用 OCR 範例完成；乾淨合成圖可正確辨識（94%），
  連字號/角度/暗+雜訊會掉字，確認需要專門訓練。
- 2026-12-12：資料集調研。TLPD（Hugging Face，MIT，3,032 張台灣車輛照，polygon 標註）
  是最易取得的台灣集；AOLP 需申請；CCPD 適合 detector 預訓練再 fine-tune。
  台灣 OCR 主流 PaddleOCR/RapidOCR；正式系統用 YOLO detector + 專門字元 recognizer + 格式先驗。
- 2026-12-12：TLPD 下載完成，轉 YOLO 格式 train 2,578 / val 454。
  雲端 CPU smoke test 3 epochs：mAP@0.5 0.9998、mAP@0.5:0.95 0.857、precision 0.995、recall 0.998。
- 2026-12-12：本機 GPU 環境搞定（torch 2.6.0+cu124、RTX 3080）。
  踩過的坑：中文資料夾路徑弄壞 data.yaml 絕對路徑（改相對路徑＋英文資料夾名）、
  torch 裝成 CPU 版（用 `python -m pip` 從 cu124 index 重裝）、
  train.py 缺 `__main__` guard 導致 Windows spawn 重跑。
- 2026-12-12：**完整訓練完成**（YOLO11n，50 epochs 設定，RTX 3080）。
  Val 454 張：**mAP@0.5 = 1.0、mAP@0.5:0.95 = 0.9599、precision 0.9999、recall 1.0**，
  推論 2.6ms/張。TLPD 車牌大而清楚、拍攝條件一致，數字飽和屬預期；
  證明 pipeline 通、模型學會了，不證明實拍場景（遠距離、斜角、夜間、機車牌）同樣準。
- 2026-12-12：`read_plate.py` 完整 pipeline 完成（裁切＋RapidOCR＋格式校正）。

## 待辦

- [ ] 實拍照片壓力測試：遠距離、斜角、夜間、機車牌，分開判斷是 detector 還是 OCR 出錯
- [ ] 量 OCR baseline 準確率，決定是否訓練專門字元 recognizer
- [ ] 視壓力測試結果補資料（自拍標註或 CCPD 預訓練）再 fine-tune
