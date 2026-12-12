#!/usr/bin/env python3
"""完整 pipeline：YOLO 框車牌 -> 裁切 -> RapidOCR 讀字 -> 格式校正。

用法（在專案資料夾裡）：
    python read_plate.py 照片.jpg
    python read_plate.py 照片1.jpg 照片2.jpg ...

輸出每張圖抓到的車牌框、OCR 原始結果、校正後結果。
標註圖和裁切圖存到 detect_out/。
"""
import re
import sys
from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR
from ultralytics import YOLO

WEIGHTS_CANDIDATES = [
    "runs/detect/runs/plate-detector/weights/best.pt",
    "runs/plate-detector/weights/best.pt",
]

# OCR 常見混淆字，依車牌格式位置校正用
LETTER_FIX = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z"}
DIGIT_FIX = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
             "Z": "2", "S": "5", "B": "8", "G": "6"}


def normalize(raw):
    """去掉分隔符號，只留英數字，大寫。"""
    return re.sub(r"[^A-Za-z0-9]", "", raw).upper()


def correct(text):
    """依台灣車牌格式（3 英文 + 4 數字，或 2 英文 + 4 數字等）校正混淆字。

    找不到符合的格式就原樣回傳，不亂改。
    """
    s = normalize(text)
    patterns = [(3, 4), (2, 4), (3, 3), (2, 3), (4, 3)]
    candidates = []
    for n_letters, n_digits in patterns:
        if len(s) != n_letters + n_digits:
            continue
        # 原始字元本來就符合位置類型的越多，這個格式越可信
        fit = sum(c.isalpha() for c in s[:n_letters]) + \
            sum(c.isdigit() for c in s[n_letters:])
        letters = "".join(LETTER_FIX.get(c, c) for c in s[:n_letters])
        digits = "".join(DIGIT_FIX.get(c, c) for c in s[n_letters:])
        if letters.isalpha() and digits.isdigit():
            candidates.append((fit, "%s-%s" % (letters, digits)))
    if candidates:
        return max(candidates)[1]
    return s


def main():
    if len(sys.argv) < 2:
        print("用法: python read_plate.py 照片.jpg [照片2.jpg ...]")
        sys.exit(1)

    weights = next((w for w in WEIGHTS_CANDIDATES if Path(w).exists()), None)
    if weights is None:
        print("找不到 best.pt，請先跑 python train.py")
        sys.exit(1)

    model = YOLO(weights)
    ocr = RapidOCR()
    out_dir = Path("detect_out")
    out_dir.mkdir(exist_ok=True)

    for path in sys.argv[1:]:
        img = cv2.imread(path)
        if img is None:
            print(path, "讀不到圖片，跳過")
            continue
        results = model.predict(img, conf=0.4, verbose=False)[0]
        print("\n%s：抓到 %d 個車牌" % (path, len(results.boxes)))
        annotated = results.plot()
        cv2.imwrite(str(out_dir / (Path(path).stem + "_annotated.jpg")), annotated)

        for i, box in enumerate(results.boxes):
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0])
            # 裁切時外擴 8%，OCR 需要一點邊距
            mx = int((x2 - x1) * 0.08)
            my = int((y2 - y1) * 0.08)
            crop = img[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx]
            crop_path = out_dir / ("%s_plate%d.jpg" % (Path(path).stem, i))
            cv2.imwrite(str(crop_path), crop)

            # 放大 2 倍再 OCR，小字比較好讀
            big = cv2.resize(crop, None, fx=2, fy=2,
                             interpolation=cv2.INTER_CUBIC)
            ocr_result, _ = ocr(big)
            if ocr_result:
                raw = "".join(r[1] for r in ocr_result)
                score = sum(r[2] for r in ocr_result) / len(ocr_result)
                print("  框 %d (conf %.3f) OCR 原始: %s (%.2f) -> 校正: %s"
                      % (i, conf, raw, score, correct(raw)))
            else:
                print("  框 %d (conf %.3f) OCR 讀不到字，裁切圖: %s"
                      % (i, conf, crop_path))


if __name__ == "__main__":
    main()
