# 車牌辨識（學習專案）

台灣車牌辨識練習：YOLO detector 找車牌位置，裁切後接 OCR 讀字，最後用台灣車牌格式校正。

## Pipeline

```
照片 -> YOLO11n detector 框車牌 -> 裁切（外擴 8%）-> 加白邊 / 多種前處理
     -> RapidOCR 讀字（段落依 x 排序，子集當候選）-> 格式校正 -> ABC-1234
```

OCR 段落注意事項（實測踩過的坑）：RapidOCR 回傳段落順序不是閱讀順序，
拼接前要依 x 座標排序；字元貼著裁切邊緣時文字偵測容易漏段，加白邊較穩；
detector 框太鬆時裁切圖會混入車身字樣（如車型徽章），所以段落子集也當候選，
用台灣車牌格式吻合度挑真正的車牌段。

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

標註圖和裁切圖存到 `detect_out/`，終端印 OCR 原始結果、校正後結果與其他候選。
指定其他權重（例如 v2）加 `--weights 路徑`。

5. 量測完整 pipeline 準確率（TLPD val，檔名當 ground truth）

```
python evaluate.py --limit 50
```

印 detector 抓到框比例、整牌完全正確率、字元準確率與失敗案例。
同樣可用 `--weights` 指定要測的權重，做 v1/v2 A/B 比較。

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
`evaluate.py --limit 50 --weights runs/detect/runs/plate-detector-v2/weights/best.pt`
跑同一套比整牌正確率（v1 baseline：detector 50/50、整牌正確 35/50 = 70%）。
`read_plate.py` 同樣用 `--weights` 指定 v2 權重測實拍照片。
確認 v2 比較好之後再切換預設權重，不要直接覆蓋舊權重。

## 檔案

- `prepare_dataset.py`：下載 TLPD，LabelMe polygon 轉 YOLO bbox，切 train/val，寫 data.yaml（相對路徑）
- `prepare_multi.py`：TLPD + EZCon + VRP 合併成 `dataset_multi/`（YOLO 格式，val 保留 TLPD val）
- `train.py`：訓練 detector，開跑前檢查 GPU（抓不到會停下警告），跑完印 mAP/precision/recall；
  `--data` 指定 data.yaml、`--name` 指定 run 名稱（重訓用新名稱避免覆蓋舊權重）
- `read_plate.py`：完整 pipeline，detector 裁切 + RapidOCR（段落排序/子集候選/多前處理）+ 台灣格式校正；
  `--weights` 指定 detector 權重
- `evaluate.py`：TLPD val 量測完整 pipeline（detector 命中率、整牌正確率、字元準確率、失敗案例）；
  `--limit` 限制張數、`--weights` 指定權重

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
- 2026-12-12：實拍測試發現 OCR 三個問題並修復：段落未依 x 排序導致順序錯亂、
  字元貼邊漏段（加白邊＋多前處理 variant 挑最佳候選）、格式校正不支援數字在前的機車牌格式。
  雲端 TLPD val 前 30 張整牌正確由舊法 9/30 提升到 21/30。
- 2026-12-12：夜間實拍 detector 框太鬆（幾乎整台車寬，混入尾燈/徽章/logo），
  同分布 val 框很緊，判定為分布外 generalization gap，不是 underfitting。
  Pipeline 先補強：OCR 段落子集當候選，徽章文字不再污染結果。
- 2026-12-12：baseline 量測（本機，`evaluate.py --limit 50`，v1 權重）：
  detector 50/50、**整牌完全正確 35/50（70.0%）**、字元準確率 82.7%（逐位置對齊，會低估）。
  失敗多為 OCR 層：開頭多讀字元、單字元混淆（M/N、W/R）、漏字；
  另有一例格式校正把正確讀數改錯（特殊格式不在假設清單內）。
- 2026-12-12：多資料集重訓（v2）腳本完成：`prepare_multi.py` 合併 TLPD + EZCon + VRP，
  `train.py --data/--name`、`read_plate.py`/`evaluate.py --weights` 供 A/B 比較。
- 2026-12-12：`prepare_multi.py` 本機合併完成，數量與預期一致：
  train 13,536（TLPD 2,578 + EZCon 3,017 + VRP 7,941）、val 454、test_extra 1,218。
- 2026-12-13：v2 訓練開跑（`plate-detector-v2`，RTX 3080）。
  Epoch 1/50：846 步、9.0 it/s、GPU 2.18G，loss box/cls/dfl = 1.018/0.905/1.123；
  TLPD val precision 0.96、recall 0.989、mAP@0.5 0.993、mAP@0.5:0.95 0.804。
  每 epoch 約 2 分鐘（含 val），50 epochs 約 1 小時 45 分，early stopping 可能提早結束。

## 待辦

- [x] 跑 `prepare_multi.py` 確認合併數量，開訓 v2（`plate-detector-v2`，訓練中）
- [ ] v2 驗收：TLPD val mAP 不退步、夜間實拍框變緊、`evaluate.py --limit 50` 整牌正確率對照 70%
- [ ] OCR 改善：開頭多讀字元的候選修剪、格式校正副作用，之後評估專門字元 recognizer
- [ ] 更多實拍壓力測試：遠距離、斜角、夜間、機車牌；視結果補 CCPD 或自拍標註資料

## 維護規則

每次功能或腳本變更，push / PR 前同步更新本 README（用法、進度紀錄、待辦），
跟程式碼同一個 push / PR 送出，不留過期文件。
