"""무언의 구조 신호 감지기 (Jetson + 카메라 + MediaPipe HandLandmarker)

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
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

# ---------------- 튜닝 값 ----------------
HOLD_SEC = 0.15        # 각 동작을 이 시간 이상 유지해야 인정
WINDOW_SEC = 3.0       # 손바닥을 편 뒤 이 시간 안에 완료해야 함
COOLDOWN_SEC = 10.0    # 경고 후 다시 저장하기까지의 간격
ALERT_SHOW_SEC = 5.0   # 경고 화면 표시 시간
LOST_SEC = 0.5         # 손이 이 시간 이상 안 보이면 초기화
THUMB_IN = 0.20        # 이 값보다 크면 엄지가 손바닥 안쪽
THUMB_OUT = 0.05       # 이 값보다 작으면 엄지가 바깥쪽

# ---------------- 수업 코드(M. MediaPipe) 설정 ----------------
MODEL = Path("src/models/MediaPipe/hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

finger_tips = (4, 8, 12, 16, 20)  # 손가락 끝 landmark의 index
angle_threshold = 160             # 손가락 펼쳐짐 여부 판단 각도 임계값

# 각 손가락의 각도를 계산할 landmark index
finger_angle_points = (
    (1, 2, 3),      # 엄지: 2번 중심
    (5, 6, 7),      # 검지: 6번 중심
    (9, 10, 11),    # 중지: 10번 중심
    (13, 14, 15),   # 약지: 14번 중심
    (17, 18, 19),   # 소지: 18번 중심
)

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


def find_model():
    """수업에서 받은 모델을 찾고, 없으면 수업과 같은 주소에서 내려받는다."""
    here = Path(__file__).resolve().parent
    for path in (MODEL, here / MODEL, here.parent / "SCHU-Vision-LLM" / MODEL):
        if path.is_file():
            return path
    path = here / MODEL
    print(f"손 인식 모델을 내려받습니다: {path}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, temp)
    temp.replace(path)
    return path


def calculate_angle(p1, p2, p3):
    """중간 점(p2) 기준으로 각도를 계산한다. (수업 코드)"""
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    cosine = np.dot(vector1, vector2) / (magnitude1 * magnitude2)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def draw_hands(frame, result, connections):
    """손 개수, 펼친 손가락 개수, 왼손/오른손, 관절을 그린다. (수업 코드)"""
    h, w = frame.shape[:2]
    font, yellow = cv2.FONT_HERSHEY_SIMPLEX, (0, 255, 255)

    total_finger_count = 0
    for hand in result.hand_landmarks:
        for i1, i2, i3 in finger_angle_points:
            if calculate_angle(hand[i1], hand[i2], hand[i3]) >= angle_threshold:
                total_finger_count += 1

    cv2.putText(frame, f"Hands: {len(result.hand_landmarks)}", (20, 35), font, 0.8, yellow, 2)
    cv2.putText(frame, f"Fingers: {total_finger_count}", (20, 70), font, 0.8, yellow, 2)

    # 반전된 화면을 기준으로 왼손과 오른손 정보 변경
    labels = ["Left" if handedness[0].category_name == "Right" else "Right"
              for handedness in result.handedness]
    text = " / ".join(labels)
    text_x = w - cv2.getTextSize(text, font, 0.8, 2)[0][0] - 20
    cv2.putText(frame, text, (text_x, 35), font, 0.8, yellow, 2)

    for hand in result.hand_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in hand]
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)
        for i, point in enumerate(points):
            color = (0, 0, 255) if i in finger_tips else (255, 0, 0)
            cv2.circle(frame, point, 6 if i in finger_tips else 4, color, -1)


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
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    base_option = python.BaseOptions(model_asset_path=str(find_model()))
    options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    cap = open_camera(args)
    if not cap.isOpened():
        raise SystemExit("카메라를 열 수 없습니다. 연결과 --source 번호를 확인하세요.")

    web = WebView(args.port) if args.web else None
    tracks = HandTracks()
    last_alert = -1e9
    fps, prev = 0.0, time.monotonic()

    try:
        with vision.HandLandmarker.create_from_options(options) as hand_detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("영상이 끝났거나 카메라 연결이 끊겼습니다.")
                    break
                now = time.monotonic()
                h, w = frame.shape[:2]

                # 이미지 반전 및 RGB로 색공간 변환 (수업 코드와 동일)
                frame = cv2.flip(frame, 0)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # 프레임 내 손 탐지
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = hand_detector.detect(mp_image)
                points = [[(p.x * w, p.y * h) for p in hand]
                          for hand in result.hand_landmarks]
                states = tracks.update(points, now, max_dist=w * 0.25)

                if any(s[2] for s in states) and now - last_alert > COOLDOWN_SEC:
                    last_alert = now
                    save_event(frame, args.out)     # 글자를 그리기 전 원본 저장

                draw_hands(frame, result, connections)
                for pts, (pose, stage, _) in zip(points, states):
                    put_text(frame, f"{pose}  step {stage}/3",
                             (int(pts[0][0]) - 60, min(int(pts[0][1]) + 30, h - 10)),
                             (0, 255, 255))

                fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
                prev = now
                put_text(frame, f"FPS {fps:.1f}", (20, 105), (0, 255, 0))
                if now - last_alert < ALERT_SHOW_SEC:
                    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 16)
                    put_text(frame, "HELP SIGNAL DETECTED", (30, 155), (0, 0, 255), 1.1)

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
