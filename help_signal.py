"""무언의 구조 신호 감지기 (Jetson + 카메라 + MediaPipe Hands)

손바닥 펴기 -> 엄지 접기 -> 네 손가락으로 감싸기 순서를 감지합니다.

  python3 help_signal.py              # Jetson CSI 캠 (수업 파이프라인)
  python3 help_signal.py --source 0   # USB 캠
  python3 help_signal.py --web        # 같은 와이파이의 브라우저에서도 보기
  python3 help_signal.py --web --no-window   # 모니터 없이 실행

종료: 화면에서 q 또는 ESC, 터미널에서 Ctrl+C
"""
import argparse
import csv
import math
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

# ---------------- 튜닝 값 ----------------
HOLD_SEC = 0.15        # 각 동작을 이 시간 이상 유지해야 인정
WINDOW_SEC = 3.0       # 손바닥을 편 뒤 이 시간 안에 완료해야 함
COOLDOWN_SEC = 10.0    # 경고 후 다시 저장하기까지의 간격
ALERT_SHOW_SEC = 5.0   # 경고 화면 표시 시간
LOST_SEC = 0.5         # 손이 이 시간 이상 안 보이면 초기화
THUMB_IN = 0.20        # 이 값보다 크면 엄지가 손바닥 안쪽
THUMB_OUT = 0.05       # 이 값보다 작으면 엄지가 바깥쪽

OPEN, TUCK, FIST, OTHER = "OPEN", "TUCK", "FIST", "OTHER"


# ---------------- 1. 손 모양 판별 ----------------
def classify(p):
    """관절 21개의 픽셀 좌표 [(x, y), ...]로 손 모양을 판별한다."""
    wrist = p[0]
    extended = folded = 0
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        d_tip, d_pip = math.dist(p[tip], wrist), math.dist(p[pip], wrist)
        extended += d_tip > d_pip * 1.10
        folded += d_tip < d_pip

    if folded == 4:
        return FIST
    if extended < 4:
        return OTHER

    # 검지 뿌리(5)=0, 새끼 뿌리(17)=1인 축에서 엄지 끝(4)의 위치.
    # 손의 회전이나 왼손/오른손에 상관없이 쓸 수 있다.
    ax, ay = p[17][0] - p[5][0], p[17][1] - p[5][1]
    tx, ty = p[4][0] - p[5][0], p[4][1] - p[5][1]
    thumb = (tx * ax + ty * ay) / max(ax * ax + ay * ay, 1e-6)
    if thumb > THUMB_IN:
        return TUCK
    if thumb < THUMB_OUT:
        return OPEN
    return OTHER


# ---------------- 2. 동작 순서 확인 ----------------
class SignalDetector:
    """OPEN -> TUCK -> FIST가 제한 시간 안에 이어지면 True를 돌려준다."""

    def __init__(self):
        self.stage = 0          # 0: 대기, 1: 손바닥 확인, 2: 엄지 확인
        self.open_time = 0.0
        self.pose = None
        self.pose_since = 0.0

    def update(self, pose, now):
        if pose != self.pose:
            self.pose, self.pose_since = pose, now
        if self.stage and now - self.open_time > WINDOW_SEC:
            self.stage = 0
        if now - self.pose_since < HOLD_SEC:
            return False

        if pose == OPEN:
            self.stage, self.open_time = 1, now
        elif pose == TUCK and self.stage == 1:
            self.stage = 2
        elif pose == FIST:
            done = self.stage == 2
            self.stage = 0      # 엄지 단계 없이 쥔 주먹은 무시
            return done
        return False


class HandTracks:
    """손목 위치가 가까운 손끼리 이어서 손마다 순서를 따로 확인한다."""

    def __init__(self):
        self.tracks = []        # [손목 좌표, 마지막 시각, SignalDetector]

    def update(self, hands, now, max_dist):
        self.tracks = [t for t in self.tracks if now - t[1] <= LOST_SEC]
        free, results = list(self.tracks), []
        for points in hands:
            wrist = points[0]
            track = min(free, key=lambda t: math.dist(t[0], wrist), default=None)
            if track is not None and math.dist(track[0], wrist) <= max_dist:
                free.remove(track)
            else:
                track = [wrist, now, SignalDetector()]
                self.tracks.append(track)
            track[0], track[1] = wrist, now
            pose = classify(points)
            fired = track[2].update(pose, now)
            results.append((pose, track[2].stage, fired))
        return results


# ---------------- 3. 감지 기록 ----------------
def save_event(frame, folder):
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    image = folder / f"{now:%Y%m%d_%H%M%S}.jpg"
    cv2.imwrite(str(image), frame)
    log = folder / "events.csv"
    is_new = not log.exists()
    with log.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["시간", "이미지"])
        writer.writerow([f"{now:%Y-%m-%d %H:%M:%S}", image.name])
    print(f"[경고] 구조 신호 감지: {image}", flush=True)


# ---------------- 4. 웹 관제 화면 ----------------
class WebView:
    PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>구조 신호 관제</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;
text-align:center}img{width:100%;max-width:960px}</style>
<h2>구조 신호 관제 화면</h2><img src="/stream" alt="실시간 영상"></html>"""

    def __init__(self, port):
        self.jpeg = None
        self.count = 0
        self.cond = threading.Condition()
        view = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    body = view.PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    self.stream()
                else:
                    self.send_error(404)

            def stream(self):
                seen = 0
                try:
                    while True:
                        with view.cond:
                            view.cond.wait_for(lambda: view.count != seen)
                            seen, jpeg = view.count, view.jpeg
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                            + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"관제 화면: http://<Jetson IP>:{port}", flush=True)

    def show(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.count += 1
                self.cond.notify_all()


# ---------------- 5. 카메라와 메인 루프 ----------------
def open_camera(args):
    if args.csi or args.source is None:
        pipeline = (
            "nvarguscamerasrc sensor-id=0 ! "
            "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
            "nvvidconv ! "
            "video/x-raw, format=BGRx ! "
            "videoconvert ! "
            "video/x-raw, format=BGR ! "
            "queue leaky=downstream max-size-buffers=1 ! "
            "appsink drop=true max-buffers=1 sync=false"
        )
        return cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not args.source.isdigit():
        return cv2.VideoCapture(args.source)       # 테스트용 영상 파일
    cap = cv2.VideoCapture(int(args.source), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def put_text(frame, text, pos, color, scale=0.7):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser(description="무언의 구조 신호 감지기")
    ap.add_argument("--source", help="USB 캠 번호 또는 영상 파일 (없으면 CSI 캠)")
    ap.add_argument("--csi", action="store_true", help="CSI 캠 사용 (기본값)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--web", action="store_true", help="웹 관제 화면 켜기")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-window", action="store_true", help="모니터 창 끄기")
    ap.add_argument("--out", type=Path, default=Path("events"))
    args = ap.parse_args()

    import mediapipe as mp
    mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils

    cap = open_camera(args)
    if not cap.isOpened():
        raise SystemExit("카메라를 열 수 없습니다. 연결과 --source 번호를 확인하세요.")

    web = WebView(args.port) if args.web else None
    tracks = HandTracks()
    last_alert = -1e9
    fps, prev = 0.0, time.monotonic()

    try:
        with mp_hands.Hands(max_num_hands=2, model_complexity=0,
                            min_detection_confidence=0.6,
                            min_tracking_confidence=0.5) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("영상이 끝났거나 카메라 연결이 끊겼습니다.")
                    break
                now = time.monotonic()
                h, w = frame.shape[:2]
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                found = result.multi_hand_landmarks or []
                points = [[(m.x * w, m.y * h) for m in hand.landmark]
                          for hand in found]
                states = tracks.update(points, now, max_dist=w * 0.25)

                if any(s[2] for s in states) and now - last_alert > COOLDOWN_SEC:
                    last_alert = now
                    save_event(frame, args.out)     # 글자를 그리기 전 원본 저장

                for hand, pts, (pose, stage, _) in zip(found, points, states):
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    put_text(frame, f"{pose}  step {stage}/3",
                             (int(pts[0][0]) - 60, min(int(pts[0][1]) + 30, h - 10)),
                             (0, 255, 255))

                fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
                prev = now
                put_text(frame, f"FPS {fps:.1f}", (10, 30), (0, 255, 0))
                if now - last_alert < ALERT_SHOW_SEC:
                    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 16)
                    put_text(frame, "HELP SIGNAL DETECTED", (30, 80), (0, 0, 255), 1.1)

                if web:
                    web.show(frame)
                if not args.no_window:
                    cv2.imshow("Help Signal", frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
