#!/usr/bin/env python3
"""多資料集合併：TLPD + EZCon 台灣車牌 + VRP 國外車牌 -> dataset_multi/（YOLO 格式）。

用法（在專案資料夾裡）：
    python -m pip install pyarrow huggingface_hub
    python prepare_multi.py

資料來源：
- TLPD：本機既有 dataset/（先跑過 prepare_dataset.py），train 2,578 / val 454。
  val 原封不動保留為 dataset_multi 的 val，重訓前後用同一份考卷比較。
- EZCon/taiwan-license-plate-detection（Hugging Face，3,353 張台灣車牌，
  parquet，polygon 標註）：train+validation 進 train，test 留作 test_extra。
  注意：該資料集頁面未標示授權（Roboflow 鏡像），僅供本機學習，勿再散布。
- keremberke/license-plate-object-detection（Hugging Face，8,823 張國外車牌，
  COCO bbox，zip）：train+valid 進 train，test 留作 test_extra。

下載總量約 440MB，存在 multi_raw/，中斷重跑會跳過已下載檔案。
dataset_multi/ 每次重跑會重建（multi_raw/ 下載快取保留）。
"""
import json
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
RAW = ROOT / "multi_raw"
OUT = ROOT / "dataset_multi"

EZCON_REPO = "EZCon/taiwan-license-plate-detection"
VRP_REPO = "keremberke/license-plate-object-detection"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------- 座標轉換（可單獨測試） ----------

def _clamp01(v):
    return max(0.0, min(1.0, float(v)))


def _yolo_line(cx, cy, bw, bh):
    """中心點+寬高（正規化）-> YOLO label 一行；退化框回傳 None。"""
    cx, cy = _clamp01(cx), _clamp01(cy)
    bw, bh = _clamp01(bw), _clamp01(bh)
    if bw < 0.001 or bh < 0.001:
        return None
    return "0 %.6f %.6f %.6f %.6f" % (cx, cy, bw, bh)


def polygon_to_yolo(points):
    """正規化 polygon [[x, y], ...] -> YOLO bbox 一行（取外接矩形）。"""
    if not points:
        return None
    xs = [_clamp01(p[0]) for p in points]
    ys = [_clamp01(p[1]) for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return _yolo_line((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


def coco_bbox_to_yolo(bbox, img_w, img_h):
    """COCO bbox [x, y, w, h]（像素）-> YOLO bbox 一行。"""
    if not bbox or not img_w or not img_h:
        return None
    x, y, w, h = [float(v) for v in bbox[:4]]
    return _yolo_line((x + w / 2) / img_w, (y + h / 2) / img_h,
                      w / img_w, h / img_h)


# ---------- 下載 ----------

def _download_urllib(url, dest):
    """直接下載（支援 .part 續傳）；dest 已存在就跳過。"""
    if dest.exists() and dest.stat().st_size > 0:
        print("  已下載，跳過:", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    headers = {}
    mode = "wb"
    if part.exists() and part.stat().st_size > 0:
        headers["Range"] = "bytes=%d-" % part.stat().st_size
        mode = "ab"
    print("  下載:", url)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp:
        if mode == "ab" and resp.status != 206:
            mode = "wb"  # 伺服器不支援續傳，從頭來
        total = resp.headers.get("Content-Length")
        total = int(total) if total else None
        done = part.stat().st_size if mode == "ab" else 0
        last_report = 0
        with open(part, mode) as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if done - last_report >= 20 * 1024 * 1024:
                    last_report = done
                    if total:
                        print("    %.0f / %.0f MB" % (done / 1e6,
                              (done + total) / 1e6 if mode == "ab"
                              else total / 1e6))
                    else:
                        print("    %.0f MB" % (done / 1e6))
    part.replace(dest)
    print("  完成:", dest.name, "%.1f MB" % (dest.stat().st_size / 1e6))
    return dest


def download_hf(repo, filename, local_root):
    """下載 HF dataset 檔案到 local_root/filename，優先 huggingface_hub。"""
    dest = local_root / filename
    if dest.exists() and dest.stat().st_size > 0:
        print("  已下載，跳過:", filename)
        return dest
    try:
        from huggingface_hub import hf_hub_download
        print("  下載:", repo, filename)
        path = hf_hub_download(repo_id=repo, filename=filename,
                               repo_type="dataset", local_dir=str(local_root))
        return Path(path)
    except Exception as e:
        print("  huggingface_hub 下載失敗（%s），改用直接連結" % e)
        url = "https://huggingface.co/datasets/%s/resolve/main/%s" % (
            repo, filename)
        return _download_urllib(url, dest)


def ezcon_shards(split):
    """列出 EZCon 某 split 的 parquet shard 檔名（HF API，失敗用已知命名）。"""
    try:
        url = "https://huggingface.co/api/datasets/" + EZCON_REPO
        with urllib.request.urlopen(url, timeout=30) as resp:
            info = json.load(resp)
        names = sorted(s["rfilename"] for s in info.get("siblings", [])
                       if s["rfilename"].startswith("data/%s-" % split)
                       and s["rfilename"].endswith(".parquet"))
        if names:
            return names
    except Exception as e:
        print("  HF API 列 shard 失敗（%s），用預設命名" % e)
    return ["data/%s-%05d-of-00012.parquet" % (split, i) for i in range(12)]


# ---------- 各資料集轉換 ----------

def _write_sample(split, name, image_bytes, lines):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "images" / split / name).write_bytes(image_bytes)
    (OUT / "labels" / split / (Path(name).stem + ".txt")).write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def convert_tlpd(counts):
    """複製既有 dataset/ 的 TLPD train/val，加 tlpd_ 前綴。"""
    src = ROOT / "dataset"
    for split in ("train", "val"):
        img_dir = src / "images" / split
        if not img_dir.exists():
            print("找不到 %s，請先跑 python prepare_dataset.py" % img_dir)
            sys.exit(1)
        n = skipped = 0
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = src / "labels" / split / (img_path.stem + ".txt")
            if not label_path.exists() or not label_path.read_text(
                    encoding="utf-8").strip():
                skipped += 1
                continue
            name = "tlpd_" + img_path.name
            (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, OUT / "images" / split / name)
            shutil.copy2(label_path,
                         OUT / "labels" / split / (Path(name).stem + ".txt"))
            n += 1
        counts[("TLPD", split)] = n
        print("TLPD %s: %d 張（跳過 %d）" % (split, n, skipped))


def convert_ezcon(counts):
    """EZCon parquet：train+validation -> train，test -> test_extra。"""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("缺 pyarrow，請先跑：python -m pip install pyarrow huggingface_hub")
        sys.exit(1)
    mapping = {"train": "train", "validation": "train", "test": "test_extra"}
    for src_split, dst_split in mapping.items():
        n = skipped = 0
        for shard in ezcon_shards(src_split):
            path = download_hf(EZCON_REPO, shard, RAW / "ezcon")
            table = pq.read_table(path)
            for row in table.to_pylist():
                image = row.get("image") or {}
                data = image.get("bytes")
                lines = []
                for polygon in row.get("xyxyxyxyn") or []:
                    line = polygon_to_yolo(polygon)
                    if line:
                        lines.append(line)
                if not data or not lines:
                    skipped += 1
                    continue
                ext = Path(image.get("path") or "").suffix.lower()
                if ext not in IMAGE_EXTS:
                    ext = ".jpg"
                name = "ezcon_%s_%05d%s" % (src_split, n, ext)
                _write_sample(dst_split, name, data, lines)
                n += 1
        counts[("EZCon", dst_split)] = counts.get(("EZCon", dst_split), 0) + n
        print("EZCon %s -> %s: %d 張（跳過 %d）"
              % (src_split, dst_split, n, skipped))


def convert_vrp(counts):
    """VRP COCO zip：train+valid -> train，test -> test_extra。"""
    mapping = {"train": "train", "valid": "train", "test": "test_extra"}
    for src_split, dst_split in mapping.items():
        zip_path = download_hf(VRP_REPO, "data/%s.zip" % src_split,
                               RAW / "vrp")
        n = skipped = 0
        with zipfile.ZipFile(zip_path) as z:
            members = {Path(m).name: m for m in z.namelist()
                       if not m.endswith("/")}
            ann_name = members.get("_annotations.coco.json")
            if ann_name is None:
                print("VRP %s zip 裡找不到 _annotations.coco.json" % src_split)
                sys.exit(1)
            coco = json.loads(z.read(ann_name).decode("utf-8"))
            boxes_by_image = defaultdict(list)
            for ann in coco.get("annotations", []):
                boxes_by_image[ann["image_id"]].append(ann["bbox"])
            for image in coco.get("images", []):
                lines = []
                for bbox in boxes_by_image.get(image["id"], []):
                    line = coco_bbox_to_yolo(bbox, image.get("width"),
                                             image.get("height"))
                    if line:
                        lines.append(line)
                member = members.get(Path(image["file_name"]).name)
                if not lines or member is None:
                    skipped += 1
                    continue
                ext = Path(image["file_name"]).suffix.lower()
                if ext not in IMAGE_EXTS:
                    ext = ".jpg"
                name = "vrp_%s_%05d%s" % (src_split, n, ext)
                _write_sample(dst_split, name, z.read(member), lines)
                n += 1
        counts[("VRP", dst_split)] = counts.get(("VRP", dst_split), 0) + n
        print("VRP %s -> %s: %d 張（跳過 %d）"
              % (src_split, dst_split, n, skipped))


def main():
    print("多資料集合併 -> dataset_multi/")
    print("下載快取:", RAW)
    if OUT.exists():
        print("重建 dataset_multi/（刪除舊的合併結果，下載快取保留）")
        shutil.rmtree(OUT)
    counts = {}
    convert_tlpd(counts)
    print("\nEZCon 台灣車牌（parquet）...")
    convert_ezcon(counts)
    print("\nVRP 國外車牌（COCO zip）...")
    convert_vrp(counts)

    (OUT / "data.yaml").write_text(
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test_extra\n"
        "names:\n"
        "  0: plate\n", encoding="utf-8")

    print("\n=== 合併結果 ===")
    totals = defaultdict(int)
    for (source, split), n in sorted(counts.items()):
        print("  %-6s %-10s %6d" % (source, split, n))
        totals[split] += n
    for split in ("train", "val", "test_extra"):
        print("  合計   %-10s %6d" % (split, totals[split]))
    print("\ndata.yaml 已寫入 dataset_multi/（val = TLPD val，重訓前後同考卷）")
    print("下一步訓練（新 run 名稱，不覆蓋舊 best.pt）：")
    print("  python train.py --data dataset_multi/data.yaml "
          "--name plate-detector-v2")


if __name__ == "__main__":
    main()
