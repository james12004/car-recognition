#!/usr/bin/env python3
"""車牌辨識範例：找出文字位置（偵測）+ 讀出內容（辨識），畫框存圖。"""
import sys
import cv2
from rapidocr_onnxruntime import RapidOCR

engine = RapidOCR()
for path in sys.argv[1:]:
    result, _elapsed = engine(path)
    img = cv2.imread(path)
    print("==", path)
    if not result:
        print("  沒認出任何文字")
        continue
    for box, text, score in result:
        pts = [(int(x), int(y)) for x, y in box]
        for i in range(4):
            cv2.line(img, pts[i], pts[(i + 1) % 4], (0, 200, 0), 3)
        print("  認出: %-14s 信心 %.0f%%" % (text, score * 100))
    out = path.replace(".jpg", "_result.jpg")
    cv2.imwrite(out, img)
    print("  標註圖:", out)
