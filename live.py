#!/usr/bin/env python3
"""即時影像讀車牌：串流/攝影機一幀一幀抓，detector 框車牌，OCR 讀字。

用法（在專案資料夾裡）：
    python live.py

來源在下面 SOURCE 那幾行切換：想用哪個就把那行的 # 拿掉，
其他行保持註解。也可以直接在指令後面給來源，不用改檔案：
    python live.py 0
    python live.py rtsp://192.168.1.10:554/stream1
    python live.py "https://www.youtube.com/watch?v=直播影片ID"

YouTube 直播網址會先用 yt-dlp 換成真正的串流網址再開，
用之前先裝：python -m pip install yt-dlp

畫面按 q 結束，按 s 存一張當下畫面到 detect_out/。
每次 OCR 讀到的字會印在終端，畫面左下角也會顯示最近 6 次。

做法：
- detector 每幀跑，框即時跟著車牌。
- OCR 比較慢（三種前處理都跑），放背景執行緒跑，不擋畫面；
  同一個框（用 IoU 對應前後幀）每 0.5 秒最多讀一次，
  讀到的結果投票，累積 3 票就印一行確認，之後票數最高的當結果。
- 串流斷掉會自動重連；影片檔播完就結束。

注意：路口/國道 CCTV 是遠景，車牌在畫面裡很小，
大多只能驗證串流跟框有沒有在動，讀不出號碼是正常的。
真的要讀號碼，攝影機要架在車牌夠大的位置（停車場出入口那種距離）。
"""
import argparse
import queue
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR
from ultralytics import YOLO

from read_plate import WEIGHTS_CANDIDATES, ocr_plate

# ===== 來源切換：把想用的那行 # 拿掉，其他行保持註解 =====
# SOURCE = "https://cctvn.freeway.gov.tw/abs2mjpg/bmjpg?camera=15771"  # 國道 CCTV 即時影像（MJPEG）；camera 編號可換
# SOURCE = 0  # 電腦 webcam（第二台就改 1）
# SOURCE = "video.mp4"  # 影片檔，換成自己的檔名
# SOURCE = "http://192.168.1.20:8080/video"  # 手機 IP Webcam app，換成手機顯示的網址
# SOURCE = "rtsp://帳號:密碼@192.168.1.10:554/stream1"  # 網路攝影機/監視器，換成自己的帳號密碼跟位址
SOURCE = "https://www.youtube.com/watch?v=VrRggVHfaWg"  # YouTube 直播（要先 pip install yt-dlp）
# ========================================================

OCR_INTERVAL = 0.5     # 同一個框兩次 OCR 至少間隔幾秒
CONFIRM_VOTES = 3      # 累積幾票才印確認
TRACK_TIMEOUT = 2.0    # 框消失幾秒後把追蹤丟掉
MIN_PLATE_WIDTH = 40   # 框寬小於這個 px 不跑 OCR（太小讀不出來，省時間）


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


class Track:
    """一台車的追蹤：框位置 + OCR 投票。"""

    _next_id = 1

    def __init__(self, box, now):
        self.id = Track._next_id
        Track._next_id += 1
        self.box = box
        self.last_seen = now
        self.last_ocr = 0.0
        self.votes = Counter()
        self.printed = None  # 已印出的確認結果

    def best(self):
        if not self.votes:
            return None, 0
        plate, count = self.votes.most_common(1)[0]
        return plate, count


def match_tracks(tracks, boxes, now):
    """把這幀的框對應到既有追蹤（IoU 最大且 > 0.3），對不到的開新追蹤。"""
    used = set()
    result = []
    for box in boxes:
        best_track, best_iou = None, 0.3
        for track in tracks:
            if track.id in used:
                continue
            score = iou(box, track.box)
            if score > best_iou:
                best_track, best_iou = track, score
        if best_track is None:
            best_track = Track(box, now)
            tracks.append(best_track)
        else:
            best_track.box = box
            best_track.last_seen = now
        used.add(best_track.id)
        result.append(best_track)
    # 消失太久的追蹤丟掉，避免舊票污染新車
    tracks[:] = [t for t in tracks if now - t.last_seen <= TRACK_TIMEOUT]
    return result


def ocr_worker(jobs, results, ocr):
    """背景跑 OCR：jobs 裡是 (track, crop)，讀完把票投進 track，
    結果丟進 results 給主執行緒印終端跟畫左下角。"""
    while True:
        item = jobs.get()
        if item is None:
            return
        track, crop = item
        try:
            raw, score, corrected, _cands = ocr_plate(ocr, crop)
        except Exception as exc:  # OCR 偶爾會因裁切太小出錯，不要讓執行緒死掉
            print("OCR 出錯（跳過這一幀）:", exc)
            continue
        # 只投格式合法的結果，亂讀的不要污染投票
        if corrected and "-" in corrected:
            track.votes[corrected] += 1
        if raw:
            results.put((track.id, raw, score, corrected))


def draw_recent(frame, recent):
    """左下角顯示最近幾次 OCR 讀到的字，半透明黑底白字。"""
    if not recent:
        return
    lines = list(recent)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
    widths = [cv2.getTextSize(t, font, scale, thick)[0][0] for t in lines]
    line_h = 28
    box_w = max(widths) + 20
    box_h = line_h * len(lines) + 14
    x0, y1 = 10, frame.shape[0] - 10
    y0 = y1 - box_h
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, text in enumerate(lines):
        y = y0 + 24 + i * line_h
        cv2.putText(frame, text, (x0 + 10, y), font, scale,
                    (255, 255, 255), thick)


def resolve_source(source):
    """YouTube 網址不是串流本身，要先用 yt-dlp 換成真正的串流網址。

    其他來源（webcam 編號、影片檔、RTSP、MJPEG）原樣回傳。
    YouTube 換出來的串流網址有時效，斷線重連時會再換一次。
    """
    if not isinstance(source, str):
        return source
    if "youtube.com/" not in source and "youtu.be/" not in source:
        return source
    try:
        import yt_dlp
    except ImportError:
        print("用 YouTube 直播要先裝 yt-dlp：python -m pip install yt-dlp")
        sys.exit(1)
    print("解析 YouTube 直播網址...")
    options = {
        # 720p 就夠了，太高畫質只是吃頻寬跟推論時間
        "format": "best[height<=720]/best",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(source, download=False)
    url = info.get("url")
    if not url and info.get("formats"):
        url = info["formats"][-1].get("url")
    if not url:
        print("解析不到串流網址，確認這是正在直播的網址。")
        sys.exit(1)
    return url


def open_source(source):
    cap = cv2.VideoCapture(resolve_source(source))
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", default=None,
                        help="來源（不給就用檔案裡 SOURCE 那行）；數字=webcam 編號")
    parser.add_argument("--weights", default="",
                        help="detector 權重路徑（預設 plate-detector-v2/best.pt）")
    parser.add_argument("--conf", type=float, default=0.4,
                        help="detector 信心門檻（預設 0.4）")
    args = parser.parse_args()

    source = SOURCE
    if args.source is not None:
        source = int(args.source) if args.source.isdigit() else args.source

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
    print("source:", source)

    model = YOLO(weights)
    ocr = RapidOCR()
    jobs = queue.Queue(maxsize=8)
    results_q = queue.Queue()
    worker = threading.Thread(target=ocr_worker,
                              args=(jobs, results_q, ocr), daemon=True)
    worker.start()

    is_file = isinstance(source, str) and not source.startswith(
        ("http://", "https://", "rtsp://"))
    cap = open_source(source)
    if not cap.isOpened():
        print("打不開來源:", source)
        print("串流的話確認網址跟網路；webcam 的話確認編號跟有沒有被其他程式占用。")
        sys.exit(1)
    print("開始讀取，畫面按 q 結束、s 存圖。")

    tracks = []
    recent = deque(maxlen=6)  # 左下角顯示的最近 OCR 結果
    fps_count, fps_time, fps = 0, time.time(), 0.0
    fail_count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_file:
                    print("影片播完了。")
                    break
                fail_count += 1
                if fail_count >= 30:  # 連續讀不到才重連，避免單幀抖動就重開
                    print("串流中斷，重新連線...")
                    cap.release()
                    time.sleep(2)
                    cap = open_source(source)
                    fail_count = 0
                continue
            fail_count = 0
            now = time.time()

            results = model.predict(frame, conf=args.conf, verbose=False)[0]
            boxes = []
            for box in results.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                boxes.append((x1, y1, x2, y2))
            current = match_tracks(tracks, boxes, now)

            # 把背景 OCR 的結果印到終端，同時留一份畫在左下角
            while True:
                try:
                    track_id, raw, score, corrected = results_q.get_nowait()
                except queue.Empty:
                    break
                stamp = datetime.now().strftime("%H:%M:%S")
                print("[%s] #%d OCR %s (%.2f) -> %s"
                      % (stamp, track_id, raw, score, corrected or "-"))
                text = "%s #%d %s -> %s" % (stamp, track_id, raw, corrected or "-")
                recent.append(text.encode("ascii", "ignore").decode())

            for track in current:
                x1, y1, x2, y2 = track.box
                # 節流 + 框夠大才送 OCR，佇列滿了就跳過這一幀
                if (x2 - x1 >= MIN_PLATE_WIDTH
                        and now - track.last_ocr >= OCR_INTERVAL):
                    mx = int((x2 - x1) * 0.08)
                    my = int((y2 - y1) * 0.08)
                    crop = frame[max(0, y1 - my):y2 + my,
                                 max(0, x1 - mx):x2 + mx].copy()
                    try:
                        jobs.put_nowait((track, crop))
                        track.last_ocr = now
                    except queue.Full:
                        pass

                plate, count = track.best()
                if plate and count >= CONFIRM_VOTES and plate != track.printed:
                    stamp = datetime.now().strftime("%H:%M:%S")
                    if track.printed is None:
                        print("[%s] 車牌 %s（%d 票）" % (stamp, plate, count))
                    else:
                        print("[%s] 車牌修正 %s -> %s（%d 票）"
                              % (stamp, track.printed, plate, count))
                    track.printed = plate

                label = plate if plate else "..."
                if plate:
                    label = "%s (%d)" % (plate, count)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

            fps_count += 1
            if now - fps_time >= 1.0:
                fps = fps_count / (now - fps_time)
                fps_count, fps_time = 0, now
            draw_recent(frame, recent)
            cv2.putText(frame, "%.0f fps  q: quit  s: save" % fps, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("plate live", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                out_dir = Path("detect_out")
                out_dir.mkdir(exist_ok=True)
                name = "live_%s.jpg" % datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(out_dir / name), frame)
                print("存圖:", out_dir / name)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        jobs.put(None)


if __name__ == "__main__":
    main()
