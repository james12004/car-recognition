# 車牌辨識

學影像辨識用的練習專案。想法很簡單：先用 YOLO 把車牌框出來，裁下來再用 OCR 讀字，最後照台灣車牌的格式修一下讀錯的字。

```
照片 -> YOLO11n 框車牌 -> 裁切（外擴 8%）-> 加白邊 / 幾種前處理都試
     -> RapidOCR 讀字（段落照 x 排序，子集跟修剪都當候選，幾種前處理投票）
     -> 格式校正 -> ABC-1234
```

做兩段的意思是找位置跟讀字是兩件事，分開處理。裁下來的車牌佔滿畫面、大小固定，OCR 才好讀，直接拿整張照片去 OCR 只會讀到一堆雜訊。

實測踩過的坑先寫在這，免得之後忘記：RapidOCR 回來的段落順序不是閱讀順序，拼起來之前要照 x 座標排好。字貼著裁切邊緣的時候很容易漏段，加白邊會穩一點。還有框太鬆的時候裁切圖會混進車身上的字，像車型徽章那種，所以段落子集也要當候選，用格式吻不吻合來挑哪段才是真的車牌。車牌邊框跟螺絲會被讀成開頭多一個字，黏在同一段裡子集救不了，所以長度多 1 的時候刪開頭/刪結尾的修剪候選也一起比，排名有扣分，正常讀對的不會被剪掉。幾種前處理要全部跑完投票，不能第一種讀出完整格式就停，高信心也可能是單字認錯，像 M 讀成 N。

## 怎麼跑

我的環境是 Windows、Python 3.11、RTX 3080（10GB）。
資料夾路徑不要有中文，ultralytics 讀 data.yaml 的時候會把路徑弄壞，我踩過。
指令一次跑一行就好，跑完看一下結果再跑下一行。

### 1. 裝套件

先裝 GPU 版 torch，順序不要反，不然之後 ultralytics 會把它拉成 CPU 版：

```
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

這行是從 PyTorch 官方 cu124 的來源裝支援 CUDA 的 torch，訓練才吃得到顯卡。`python -m pip` 是確保裝進現在這個 Python，不要裝到別的地方去。

再裝其他要用的：

```
python -m pip install ultralytics huggingface_hub pillow opencv-python-headless rapidocr-onnxruntime
```

這行裝 YOLO 的框架、下載資料集的工具、處理圖片的 pillow 跟 opencv，還有 OCR 引擎。

裝完檢查一下 GPU 有沒有抓到：

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

這行會印版本、CUDA 能不能用、顯卡型號。看到帶 `+cu124` 的版本、`True`、還有 `NVIDIA GeForce RTX 3080` 就是對的。

### 2. 下載 TLPD 資料集

```
python prepare_dataset.py
```

這行下載 TLPD（台灣車牌，MIT 授權），把標註轉成 YOLO 格式，切成 train 2,578 / val 454，順便寫好 `dataset/data.yaml`。下載到一半斷掉沒關係，重跑會接著下。

### 3. 訓練 v1（只用 TLPD）

```
python train.py
```

這行拿 YOLO11n 的預訓練權重來 fine-tune，50 epochs、imgsz 640、batch 16，連續 15 epochs 沒進步就 early stop。開跑前會先檢查 GPU，抓不到會停下來警告，不會偷偷用 CPU 訓到天荒地老。訓完的權重在 `runs/detect/runs/plate-detector/weights/best.pt`。

如果跳 CUDA OOM，就是顯卡記憶體不夠，batch 調小重跑：

```
python train.py --batch 8
```

這行把一次餵的圖從 16 張降到 8 張，記憶體用量減半，就是慢一點而已。

訓練到一半中斷想接著訓，不要重跑 train.py，那會從頭來。用這個：

```
yolo train resume model=runs/detect/runs/plate-detector/weights/last.pt
```

這行從上次存的 last.pt 接著訓，epoch 數跟 optimizer 狀態都接得上。

### 4. 辨識一張照片

```
python read_plate.py 照片.jpg
```

這行跑完整流程：框車牌、裁切、OCR 讀字、格式校正。終端會印 OCR 原始結果、校正後的、還有其他候選，括號裡的票數是幾種前處理讀出同一結果。標註圖跟裁切圖存在 `detect_out/`。

想用 v2 的權重測同一張照片就加 `--weights`：

```
python read_plate.py --weights runs/detect/runs/plate-detector-v2/weights/best.pt 照片.jpg
```

跟上一行做同一件事，差別只有 detector 換成 v2 的權重，拿來跟 v1 比框畫得準不準。

### 5. 量準確率

```
python evaluate.py --limit 50
```

這行拿 TLPD val 前 50 張跑完整流程，檔名就是正確答案，會印框抓到幾張、整牌全對幾張、字元準確率、失敗類型統計，還有失敗的案例（正確答案、類型、OCR 原始、校正後、其他候選）。v1 的 baseline 是框 50/50、整牌正確 35/50（70%），v2 是 36/50（72%）、字元準確率 85.7%，改 OCR 之後跑同一套跟這兩個數字比。

v2 跑同一套來比：

```
python evaluate.py --limit 50 --weights runs/detect/runs/plate-detector-v2/weights/best.pt
```

測的還是同樣那 50 張，只是權重換 v2，數字直接跟 v1 的 70% 對照，看有沒有退步。

### 6. 即時影像

```
python live.py
```

這行開即時模式，預設接一支 YouTube 直播先測。來源在 `live.py` 開頭 `SOURCE` 那幾行切換，想用哪個就把那行的 `#` 拿掉，其他行保持註解，webcam、影片檔、手機串流、RTSP 監視器、YouTube 直播都有範例行。YouTube 網址會先用 yt-dlp 換成真正的串流網址，用之前先跑 `python -m pip install yt-dlp`。畫面會即時畫框跟讀到的號碼，每次 OCR 讀到的字會印在終端、畫面左下角也會顯示最近 6 次，累積 3 票確認的車牌另外印一行，按 q 結束、s 存圖。路口 CCTV 是遠景，車牌太小讀不出號碼是正常的，那個只能測串流跟框有沒有在動；真的要讀號碼，攝影機要架在車牌夠大的距離。

## 多資料集重訓（v2）

只用 TLPD 訓出來的模型，在同樣拍法的照片上框很緊，但夜間拍的、反光的，框就會鬆到幾乎整台車寬。TLPD 的照片條件太一致了，模型沒看過那種情況。所以 v2 多合兩個資料集進來一起訓：EZCon 台灣車牌（Hugging Face，3,353 張，頁面沒寫授權，自己本機練就好不要散布）跟 keremberke 的國外車牌 VRP（Hugging Face，8,823 張）。下載大概 440MB，存在 `multi_raw/`，中斷重跑會跳過下好的。

先裝合併資料要用的套件：

```
python -m pip install pyarrow huggingface_hub
```

這行裝讀 parquet 的 pyarrow（EZCon 的資料是 parquet 格式）和下載工具。

下載加合併：

```
python prepare_multi.py
```

這行把 EZCon、VRP 下下來，跟本機的 TLPD 合在一起轉成 YOLO 格式，輸出到 `dataset_multi/`，最後會印各來源的數量。正常的話是 train 13,536（TLPD 2,578 + EZCon 3,017 + VRP 7,941）、val 454（還是 TLPD 的 val，訓前訓後同一份考卷才比得出來）、test_extra 1,218（另外留著檢查，不參與訓練）。

開訓：

```
python train.py --data dataset_multi/data.yaml --name plate-detector-v2
```

跟 v1 同一支腳本，`--data` 換成合併後的資料集，`--name` 讓它存到新的資料夾，不要把舊的 `plate-detector/best.pt` 蓋掉，舊的要留著對照。步數大概是 v1 的 5.25 倍，50 epochs 跑滿差不多 1 小時 45 分。

訓完怎麼驗收：先看 val mAP，跟 v1 的 mAP@0.5:0.95 = 0.9599 比，不要退步。再用上面第 4、5 步的 `--weights` 指令，拿同一張夜間照片看框有沒有變緊，evaluate 跑同一套比整牌正確率。v2 已經驗收通過了，`read_plate.py` 跟 `evaluate.py` 的預設權重都換成 v2，找不到才退回 v1。舊的 v1 權重還留著，要比對隨時用 `--weights` 指過去。

## 檔案在幹嘛

- `prepare_dataset.py`：下載 TLPD，標註轉 YOLO 格式，切 train/val，寫 data.yaml（相對路徑，中文路徑那個坑就是這樣避開的）
- `prepare_multi.py`：TLPD + EZCon + VRP 合併成 `dataset_multi/`，val 還是 TLPD 的
- `train.py`：訓練 detector，開跑前檢查 GPU，訓完印 mAP/precision/recall。`--data` 選資料集、`--name` 選輸出資料夾
- `read_plate.py`：完整流程，框車牌 + OCR + 格式校正。候選有段落子集跟多一字的修剪，幾種前處理投票挑結果。`--weights` 選要用哪個權重
- `evaluate.py`：量完整流程的準確率，失敗清單會標類型（多字/漏字/單字錯）跟其他候選。`--limit` 限制張數、`--weights` 選權重
- `live.py`：即時影像模式，來源在檔案開頭 `SOURCE` 那幾行用註解切換（CCTV 串流/webcam/影片檔/手機/RTSP/YouTube 直播，YouTube 要先裝 yt-dlp）。detector 每幀跑，OCR 放背景執行緒節流讀，同一個框的結果投票，3 票確認印一行

資料集、訓練輸出、權重檔都不進 repo（看 .gitignore），clone 下來之後跑 prepare + train 就能重建。

## 原理速記

自己整理一下，免得過陣子忘記當初在幹嘛。

- YOLO 是 single-shot detector，一次 forward 就把所有框的位置跟類別都吐出來。YOLO11n 大概 2.59M 參數，backbone 抽特徵、neck 把不同尺度的特徵融合、Detect head 在三個尺度上出框。這邊類別只有 plate 一種，nc 從 80 改成 1。
- Fine-tuning 就是拿 COCO 預訓練好的權重來改，底層特徵是通用的不用重學，所以 2,578 張圖就夠把它調成只認車牌。
- Val 是模型沒看過的考卷，用來看有沒有 overfitting。平常講的 mAP 都是 val 的數字，不要拿 train 的來騙自己。
- 1 epoch 就是把 train 圖全部看過一遍。batch 16 是一次餵 16 張更新一次權重，v1 是 162 步/epoch。Loss 分三個：box 管框的位置、cls 管類別、dfl 管框邊界的精細分佈。Optimizer 用 AdamW，lr=0.002，有開 AMP 加速。
- Augmentation 是訓練時即時把圖變形擴增：mosaic、左右翻轉、HSV、縮放。最後 10 epochs 會關掉 mosaic，讓模型收尾。
- Early stopping：val mAP 連續 15 epochs 沒進步就停。`best.pt` 存的是 val 最好那個 epoch，不是最後一個，所以訓過頭的權重不會被選到。
- 指標怎麼看：precision 是畫出來的框有多少是真的，recall 是真的車牌抓到多少。mAP@0.5 是 IoU 超過 0.5 就算對，mAP@0.5:0.95 是門檻從 0.5 一路加嚴到 0.95 再平均，考的是框畫得多準。
- Windows 的坑：dataloader 的 worker 用 spawn 啟動，會重新 import 主腳本，所以訓練入口一定要放在 `if __name__ == "__main__":` 裡面，不然每個 worker 都會自己再跑一次訓練，我踩過。

## 進度紀錄

- 2026-12-12：先做了通用 OCR 的小範例。乾淨的合成圖讀得出來（94%），但加連字號、斜角、變暗加雜訊就開始掉字。結論是通用 OCR 不夠，要自己訓。
- 2026-12-12：找資料集。TLPD（Hugging Face，MIT，3,032 張台灣車輛照）是最容易拿到的台灣集；AOLP 要申請；CCPD 很大，適合先預訓練再 fine-tune。OCR 的部分台灣主流是 PaddleOCR/RapidOCR，正式系統通常是 YOLO detector + 專門的字元 recognizer + 格式先驗。
- 2026-12-12：TLPD 下載完成，轉好 YOLO 格式，train 2,578 / val 454。雲端 CPU 先跑 3 epochs smoke test 確認流程通：mAP@0.5 0.9998、mAP@0.5:0.95 0.857、precision 0.995、recall 0.998。
- 2026-12-12：本機 GPU 環境搞定（torch 2.6.0+cu124、RTX 3080）。踩過的坑：中文資料夾讓 data.yaml 的絕對路徑壞掉（改相對路徑 + 資料夾改英文名）、torch 裝成 CPU 版（用 `python -m pip` 從 cu124 來源重裝）、train.py 沒加 `__main__` guard，Windows spawn 一直重跑。
- 2026-12-12：v1 完整訓練完成。Val 454 張：mAP@0.5 = 1.0、mAP@0.5:0.95 = 0.9599、precision 0.9999、recall 1.0，推論 2.6ms/張。數字這麼漂亮是因為 TLPD 的車牌又大又清楚、拍法一致，飽和很正常。這只能證明流程通、模型有學起來，不代表實拍的遠距離、斜角、夜間、機車牌也這麼準。
- 2026-12-12：`read_plate.py` 完整流程做好了，裁切 + RapidOCR + 格式校正。
- 2026-12-12：拿實拍照片測，OCR 出三個問題，都修了：段落沒照 x 排序所以順序亂掉、字貼邊會漏段（加白邊 + 幾種前處理都試挑最好的）、格式校正不支援數字在前的機車牌。修完雲端測 TLPD val 前 30 張，整牌正確從 9/30 變 21/30。
- 2026-12-12：夜間實拍的框鬆到幾乎整台車寬，尾燈徽章 logo 全包進去。但 val 的框很緊，所以這不是沒訓好，是分布外 generalization 的問題，模型沒看過這種照片。先在流程上補強：OCR 段落子集當候選，徽章的字就不會混進結果。
- 2026-12-12：量 baseline（本機，`evaluate.py --limit 50`，v1 權重）：框 50/50、整牌完全正確 35/50（70.0%）、字元準確率 82.7%（逐位置對齊的算法，會低估）。失敗的大多是 OCR 的問題：開頭多讀一個字、單字認錯（M/N、W/R）、漏字。還有一例是格式校正把本來讀對的改錯，那個格式不在假設清單裡，之後修。
- 2026-12-12：v2 多資料集的腳本做好了：`prepare_multi.py` 合併三個資料集，`train.py` 加 `--data/--name`，`read_plate.py` 跟 `evaluate.py` 加 `--weights` 方便 A/B 比。
- 2026-12-12：`prepare_multi.py` 在本機跑完了，數量跟預期一模一樣：train 13,536、val 454、test_extra 1,218。
- 2026-12-13：v2 開訓了（`plate-detector-v2`，RTX 3080）。Epoch 1/50：846 步、9.0 it/s、GPU 用 2.18G，loss box/cls/dfl = 1.018/0.905/1.123，val precision 0.96、recall 0.989、mAP@0.5 0.993、mAP@0.5:0.95 0.804。每 epoch 大概 2 分鐘，跑滿 50 epochs 約 1 小時 45 分，early stop 的話會提早結束。
- 2026-12-13：v2 訓到 epoch 41 中途 crash。錯誤是 dataloader worker 裡 cv2 分配不到記憶體（Insufficient memory），是系統 RAM 被吃滿，不是 GPU OOM，GPU 當時才用 3.81G。Epoch 40 的 val：precision 1、recall 1、mAP@0.5 1、mAP@0.5:0.95 0.948，已經接近 v1 的 0.9599。best.pt 跟 last.pt 都存到 epoch 40 了，沒有白訓。之後用 resume 從 last.pt 接著訓剩下的，workers 調少一點避免 RAM 再爆。
- 2026-12-13：v2 resume 訓完了。Val 454 張：precision 1、recall 1、mAP@0.5 1、mAP@0.5:0.95 0.957，跟 v1 的 0.9599 差不多，沒有退步。evaluate 同一套 50 張：框 50/50、整牌正確 36/50（72%，v1 是 35/50）、字元準確率 85.7%（v1 是 82.7%）。夜間那張實拍框也精準抓到了，不再是整台車寬。驗收通過，預設權重換成 v2。剩下的失敗還是 OCR 的問題：開頭多讀字、單字認錯、漏字，detector 這邊先告一段落。
- 2026-12-16：OCR 候選邏輯改了，本機驗收通過。長度比合法格式多 1 時補刪開頭/刪結尾的修剪候選（排名扣分，正常結果優先）；拿掉第一種前處理讀好就停的 early exit，三種前處理都跑，同一結果的票數算進排名；evaluate 失敗清單加印類型、校正後結果跟其他候選。同權重同資料成對比較，evaluate 前 50 張：main 整牌 34/50、字元 80.9%，改完 38/50、字元 89.9%。完整 454 張：main 整牌 304/454（67.0%）、字元 82.8%，改完 323/454（71.1%）、字元 86.1%，detector 兩邊都 454/454。多對 19 張，修掉的大多是開頭多讀一字那類。剩下的失敗以單字錯（51）跟漏字（39）為主，還有格式清單沒有的組合會被校正改錯，像 H3T761、7637S7，之後再處理。

- 2026-12-16：加了 `live.py` 即時模式。來源在檔案開頭用註解切換，預設先接 YouTube 直播測，國道 CCTV 公開串流（MJPEG）也有範例行，webcam、影片檔、手機串流、RTSP、YouTube 直播都有範例行（YouTube 用 yt-dlp 解析網址）。detector 每幀跑，OCR 放背景執行緒，同一個框每 0.5 秒最多讀一次、結果投票，3 票確認印一行，串流斷掉自動重連。雲端只驗了追蹤/投票邏輯（假 OCR），串流跟畫面要在本機測。CCTV 是遠景，車牌太小讀不出號碼正常，真的讀號碼要等接自己的攝影機、車牌夠大才行。

- 2026-12-19：補格式清單的洞。七代車牌短編碼區不是全英文，英數-數數數數（5B-2993）、數數數數-英數（7637-S7）、英數英-數數數（H3T-761）都真的有發過，之前格式清單只列全英文，讀對的會被校正改錯。現在格式改成每個編碼區標類型：全英文、全數字、英數混合（至少一碼英文）、混合但第一碼英文。混合區原樣保留不校正，那個位置本來就兩種都可能。雲端假 OCR 邏輯檢查通過（舊的 19 個案例加混合格式案例），準確率要在本機跑 evaluate 454 張跟 323/454 比。

## 待辦

- [x] 跑 `prepare_multi.py` 確認數量，v2 開訓（訓練中）
- [x] v2 驗收：val mAP 不退步、夜間照片框變緊、evaluate 整牌正確率跟 70% 比（通過，預設權重已換 v2）
- [x] OCR 候選修剪跟前處理投票：完整 454 張整牌 304 -> 323，驗收通過
- [ ] OCR 再改善：格式清單的洞補了（混合編碼區），等本機 evaluate 驗收。單字錯跟漏字還是大宗，之後再看要不要訓專門的字元 recognizer
- [ ] 多拍幾張實拍來測：遠距離、斜角、夜間、機車牌。看結果決定要不要補 CCPD 或自己標註
- [x] `live.py` 本機驗收：國道 CCTV 串流跟 YouTube 直播都測過，框、OCR、終端跟畫面左下角顯示正常。最終想接自己的攝影機（RTSP 那行換網址）

## 維護規則

改功能或腳本的時候，README 要一起改，push / PR 前就改好，跟程式碼同一個 push 送出去，不要留過期的文件。
指令一行一個 code block，下面寫這行在幹嘛、跑完應該看到什麼，不要把好幾行塞在同一個 block 裡。
語氣寫得像人寫的就好，句子短一點、白話一點，不要寫得像產品手冊。
不要自問自答，直接講就好，像「做兩段的意思是……」，不要寫「為什麼拆兩段？」再自己回答。
