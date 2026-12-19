#!/usr/bin/env python3
"""完整 pipeline：YOLO 框車牌 -> 裁切 -> RapidOCR 讀字 -> 格式校正。

用法（在專案資料夾裡）：
    python read_plate.py 照片.jpg
    python read_plate.py 照片1.jpg 照片2.jpg ...
    python read_plate.py --weights runs/detect/runs/plate-detector-v2/weights/best.pt 照片.jpg

輸出每張圖抓到的車牌框、OCR 原始結果、校正後結果。
標註圖和裁切圖存到 detect_out/。

OCR 注意事項（實測踩過的坑）：
- RapidOCR 回傳的文字段落順序不保證由左到右，拼接前必須依 x 座標排序，
  不然會讀出 EWA5 這種順序錯亂的結果（實際是 572-EWA）。
- 字元貼著裁切圖邊緣時，文字偵測容易漏段或切段；加白邊再 OCR 明顯較穩。
- 不同縮放/二值化前處理各有勝負，所以跑多個 variant，
  再用「台灣車牌格式吻合度 + OCR 信心 + variant 共識」挑最佳候選。
  不要提早停：第一個 variant 高信心讀出完整格式也可能是單字認錯，
  其他 variant 投的票要算進去才壓得過它。
- detector 框太鬆（夜間/反光等分布外場景）時裁切圖會混入車身字樣，
  所以段落子集也當候選，避免徽章/logo 文字污染結果。
- 車牌邊框/螺絲常被讀成開頭或結尾多一個字，黏在同一段裡時
  段落子集救不了，所以長度比合法格式多 1 時，
  刪開頭/刪結尾一字的修剪候選也一起比，帶 penalty 排名。
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR
from ultralytics import YOLO

WEIGHTS_CANDIDATES = [
    "runs/detect/runs/plate-detector-v2/weights/best.pt",
    "runs/detect/runs/plate-detector/weights/best.pt",
    "runs/plate-detector/weights/best.pt",
]

# OCR 常見混淆字，依車牌格式位置校正用
LETTER_FIX = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z",
              "4": "A", "6": "G", "7": "T"}
DIGIT_FIX = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
             "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4", "T": "7"}

# 台灣車牌格式：(前段字數, 後段字數, 前段類型, 後段類型)
# 類型 L=全英文、D=全數字、M=英數混合（至少一碼英文）、
# M2=混合但第一碼是英文（後段短編碼區的規則，數英結尾沒發過）。
# 七代車牌短編碼區不全是英文：英數-數數數數、數英-數數數數、
# 數數數數-英數都真的有發過，只列全英文會把讀對的改錯，
# 像 5B-2993、7637-S7、H3T-761。
# 只列真實存在的格式，格式先驗才不會把多讀的字元也當合理結果。
PATTERNS = [
    (3, 4, "L", "D"),    # ABC-1234
    (2, 4, "M", "D"),    # AB-1234 / A1-1234 / 1A-1234
    (3, 3, "M", "D"),    # ABC-123 / H3T-761
    (3, 3, "D", "M2"),   # 123-ABC / 123-A1C
    (2, 3, "M", "D"),    # AB-123 / A1-123
    (3, 2, "D", "M2"),   # 123-AB / 123-A1
    (4, 2, "D", "M2"),   # 1234-AB / 7637-S7
]


def normalize(raw):
    """去掉分隔符號，只留英數字，大寫。"""
    return re.sub(r"[^A-Za-z0-9]", "", raw).upper()


def _block(block, kind):
    """檢查一個編碼區合不合類型，回傳 (fit, 校正後字串) 或 None。

    fit 是原始字元符合位置類型的數量。混合區英數都接受，
    原樣保留不校正——那個位置本來就可能是英文也可能是數字，
    亂改反而把讀對的改錯。混合區至少要有一碼英文，
    全數字的不算（租賃車那種全數字例外先不管）。
    """
    if kind == "L":
        fixed = "".join(LETTER_FIX.get(c, c) for c in block)
        if not fixed.isalpha():
            return None
        return sum(c.isalpha() for c in block), fixed
    if kind == "D":
        fixed = "".join(DIGIT_FIX.get(c, c) for c in block)
        if not fixed.isdigit():
            return None
        return sum(c.isdigit() for c in block), fixed
    if kind == "M":
        if not any(c.isalpha() for c in block):
            return None
        return len(block), block
    # M2：第一碼英文，其餘英數都可
    if not block[0].isalpha():
        return None
    return len(block), block


def _pattern_candidates(s):
    """回傳 [(fit, 校正後字串), ...]，fit 是原始字元符合位置類型的數量。"""
    out = []
    for idx, (n_first, n_second, kind_first, kind_second) in enumerate(PATTERNS):
        if len(s) != n_first + n_second:
            continue
        first = _block(s[:n_first], kind_first)
        second = _block(s[n_first:], kind_second)
        if first and second:
            # 常見格式給一點優先權，避免罕見格式搶走同分結果
            priority = (len(PATTERNS) - idx) * 0.01
            out.append((first[0] + second[0] + priority,
                        "%s-%s" % (first[1], second[1])))
    return out


def correct(text):
    """依台灣車牌格式校正混淆字，找不到符合的格式就原樣回傳，不亂改。"""
    s = normalize(text)
    candidates = _pattern_candidates(s)
    if candidates:
        return max(candidates)[1]
    return s


def format_fit(text):
    """原始字串與台灣車牌格式的吻合度（0 = 長度/格式完全不合）。"""
    candidates = _pattern_candidates(normalize(text))
    return max((fit for fit, _ in candidates), default=0.0)


def join_segments(ocr_result):
    """把 OCR 文字段落依 x 座標由左到右拼接，回傳 (文字, 加權平均信心)。

    RapidOCR 回傳順序是偵測順序，不是閱讀順序，不排序會拼出錯序結果。
    """
    segments = sorted(ocr_result, key=lambda r: min(p[0] for p in r[0]))
    text = "".join(r[1] for r in segments)
    total_len = sum(len(r[1]) for r in segments) or 1
    score = sum(r[2] * len(r[1]) for r in segments) / total_len
    return text, score


def _pad_white(img, pad):
    return cv2.copyMakeBorder(img, pad, pad, pad, pad,
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def ocr_variants(crop):
    """產生幾種前處理版本讓 OCR 各跑一次，互補彼此漏讀的情況。"""
    h = crop.shape[0]
    pad = max(16, int(h * 0.35))
    variants = [("pad", _pad_white(crop, pad))]

    # 縮到固定高度 64 再加白邊：字元太大時文字偵測反而容易切段
    if h != 64:
        scale = 64 / h
        resized = cv2.resize(crop, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC if scale > 1
                             else cv2.INTER_AREA)
        variants.append(("h64+pad", _pad_white(resized, 16)))

    # Otsu 二值化：反光/陰影下有時比原圖穩
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    variants.append(("otsu+pad",
                     _pad_white(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR), pad)))
    return variants


# 修剪候選的排名扣分：未修剪的完整候選永遠優先，
# 修剪只用來救多讀一字、長度不合格式的情況。
TRIM_PENALTY = 1.0
# 每多一個 variant 投同一結果加的分：壓得過單一 variant 的信心差，
# 但壓不過格式吻合度差一整字（2 分），格式先驗還是最優先。
VOTE_BONUS = 0.75


def _trimmed_candidates(raw):
    """多讀一字時的修剪候選，回傳 [(標籤, 修剪後字串), ...]。

    只在長度比合法格式多 1（合法 5-7 字，所以讀到 6-8 字）時產生，
    而且修剪後要能校正成合法格式才算候選，避免亂剪出假車牌。
    """
    s = normalize(raw)
    if len(s) not in (6, 7, 8):
        return []
    out = []
    for label, trimmed in (("trim-head", s[1:]), ("trim-tail", s[:-1])):
        if "-" in correct(trimmed):
            out.append((label, trimmed))
    return out


def ocr_plate(ocr, crop):
    """對車牌裁切圖跑多 variant OCR，挑最佳候選。

    回傳 (raw, score, corrected, candidates)；
    candidates 是 [(variant 名稱, raw, score, corrected, 票數), ...]
    依好壞排序，票數是幾個 variant 讀出同一校正結果。
    完全讀不到字時 raw 為空字串。
    """
    # key 用校正後結果：不同 variant 讀法略有差異但校正成同一車牌時，
    # 算同一候選的票。校正不出合法格式的用原始字串當 key。
    seen = {}

    def add(name, raw, score, penalty=0.0):
        if not normalize(raw):
            return
        corrected = correct(raw)
        key = normalize(corrected)
        entry = seen.get(key)
        if entry is None:
            seen[key] = {"name": name, "raw": raw, "score": score,
                         "corrected": corrected, "penalty": penalty,
                         "variants": {name.split("+trim-")[0]}}
            return
        entry["variants"].add(name.split("+trim-")[0])
        # 代表候選留 penalty 低的；同 penalty 留信心高的
        if penalty < entry["penalty"] or \
                (penalty == entry["penalty"] and score > entry["score"]):
            entry.update(name=name, raw=raw, score=score,
                         corrected=corrected, penalty=penalty)

    for name, variant in ocr_variants(crop):
        result, _ = ocr(variant)
        if not result:
            continue
        # detector 框太鬆時裁切圖會混入車身字樣（如 A3 車型徽章、車廠 logo），
        # OCR 會把那些也讀成段落。所以除了全部段落拼接，
        # 也把每個連續段落子集當候選，讓格式吻合度去挑真正的車牌段。
        segments = sorted(result, key=lambda r: min(p[0] for p in r[0]))
        for i in range(len(segments)):
            for j in range(i + 1, len(segments) + 1):
                raw, score = join_segments(segments[i:j])
                add(name, raw, score)
                # 多讀的字黏在同一段裡時子集救不了，補修剪候選
                for label, trimmed in _trimmed_candidates(raw):
                    add("%s+%s" % (name, label), trimmed, score,
                        penalty=TRIM_PENALTY)

    def rank(entry):
        # 格式吻合度優先（讀完整、位置類型對），共識票數次之，OCR 信心最後
        return format_fit(entry["raw"]) * 2 + entry["score"] \
            + (0.5 if "-" in entry["corrected"] else 0) \
            + VOTE_BONUS * (len(entry["variants"]) - 1) \
            - entry["penalty"]

    entries = sorted(seen.values(), key=rank, reverse=True)
    candidates = [(e["name"], e["raw"], e["score"], e["corrected"],
                   len(e["variants"])) for e in entries]
    if not candidates:
        return "", 0.0, "", []
    _, raw, score, corrected, _votes = candidates[0]
    return raw, score, corrected, candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="",
                        help="detector 權重路徑（預設用 plate-detector-v2/best.pt，找不到才退回 v1）")
    parser.add_argument("photos", nargs="+", help="照片路徑")
    args = parser.parse_args()

    if args.weights:
        weights = args.weights if Path(args.weights).exists() else None
        if weights is None:
            print("找不到指定的權重:", args.weights)
            sys.exit(1)
    else:
        weights = next((w for w in WEIGHTS_CANDIDATES if Path(w).exists()), None)
        if weights is None:
            print("找不到 best.pt，請先跑 python train.py")
            sys.exit(1)
    print("weights:", weights)

    model = YOLO(weights)
    ocr = RapidOCR()
    out_dir = Path("detect_out")
    out_dir.mkdir(exist_ok=True)

    for path in args.photos:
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

            raw, score, corrected, candidates = ocr_plate(ocr, crop)
            if raw:
                print("  框 %d (conf %.3f) OCR 原始: %s (%.2f, %d 票) -> 校正: %s"
                      % (i, conf, raw, score, candidates[0][4], corrected))
                for name, cand_raw, cand_score, cand_fixed, votes \
                        in candidates[1:5]:
                    print("      其他候選 [%s] %s (%.2f, %d 票) -> %s"
                          % (name, cand_raw, cand_score, votes, cand_fixed))
            else:
                print("  框 %d (conf %.3f) OCR 讀不到字，裁切圖: %s"
                      % (i, conf, crop_path))


if __name__ == "__main__":
    main()
