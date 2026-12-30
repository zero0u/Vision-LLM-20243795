"""무언의 구조 신호 감지 + 상황 설명 시스템 (최종 프로젝트)

카메라 -> 밝기 보정 -> 손 인식 -> 동작 순서 확인 -> 경고
                    -> 사람 탐지(YOLO) -> Gemma가 상황 설명, 질문에 답변

실행 (vision-llm 폴더에서):
  python help_final.py                 # 전체 기능
  python help_final.py --no-llm        # Gemma 없이 감지만
  python help_final.py --source 0      # USB 캠
종료: 영상 창에서 q
질문: 실행 중 터미널에 입력하고 Enter (예: 몇 번 감지됐어?)
"""
import argparse
import base64
import csv
import queue
import select
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import cupy as cp               # GPU 배열 연산 (3장 G)
except ImportError:
    cp = None


# ==================== 설정 ====================
HAND_MODEL = "src/models/MediaPipe/hand_landmarker.task"
YOLO_MODELS = ("src/models/YOLO/yolo11n_int8.engine",    # 있는 것 중 가장 앞의 모델 사용
               "src/models/YOLO/yolo11n_fp16.engine",
               "src/models/YOLO/yolo11n.pt")
GEMMA_MODEL = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
GEMMA_MMPROJ = "src/models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf"
OUTPUT_DIR = Path("src/output/events")

open_angle = 150      # 이 각도 이상이면 편 손가락
fold_angle = 120      # 이 각도 이하면 접은 손가락
hold_frames = 3       # 같은 손 모양이 이만큼 이어져야 인정
time_limit = 3.0      # 손바닥을 편 뒤 이 시간(초) 안에 끝내야 함
cooldown = 10.0       # 경고 후 다시 경고하기까지의 간격(초)
dark_level = 90       # 평균 밝기가 이보다 낮으면 CLAHE 적용
yolo_interval = 5     # 이 프레임마다 한 번씩 사람 탐지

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


# ==================== 1. 이미지 처리 (2장) ====================
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def enhance_dark(frame):
    """어두운 화면만 LAB의 L 채널에 CLAHE를 적용해 손이 잘 보이게 한다. (2장 G)"""
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    if l.mean() >= dark_level:
        return frame, False
    lab = cv2.merge((clahe.apply(l), a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), True


def sharpness(frame):
    """Sobel edge 강도의 평균. 클수록 흔들림이 적은 사진이다. (2장 D)"""
    gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return cv2.magnitude(dx, dy).mean()


def motion_trail(frames):
    """최근 프레임을 가중합해 움직임을 사진 한 장에 담는다. (3장 G 잔상 효과)"""
    xp = cp if cp is not None else np
    weights = np.linspace(0.3, 1.0, len(frames), dtype=np.float32)
    weights /= weights.sum()
    output = xp.zeros(frames[0].shape, dtype=xp.float32)
    for frame, weight in zip(frames, weights):
        output += xp.asarray(frame).astype(xp.float32) * float(weight)
    if cp is not None:
        output = cp.asnumpy(output)
    return output.clip(0, 255).astype(np.uint8)


# ==================== 2. 손 모양 판별 (2장 M) ====================
finger_angle_points = ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19))


def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
    magnitude = np.linalg.norm(vector1) * np.linalg.norm(vector2)
    if magnitude == 0:
        return 0.0
    cosine = np.dot(vector1, vector2) / magnitude
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def classify(hand, points):
    """OPEN(손바닥), TUCK(엄지 접음), FIST(감싸 쥠), NONE(그 외)"""
    angles = [calculate_angle(hand[a], hand[b], hand[c]) for a, b, c in finger_angle_points]
    open_count = sum(angle >= open_angle for angle in angles)
    fold_count = sum(angle <= fold_angle for angle in angles)

    # 엄지 끝(4)이 새끼 뿌리(17)에 손바닥 너비보다 가까우면 안쪽으로 접은 것
    thumb = np.linalg.norm(np.subtract(points[4], points[17]))
    palm = np.linalg.norm(np.subtract(points[5], points[17]))

    if open_count == 4:
        return "TUCK" if thumb < palm else "OPEN"
    if fold_count == 4:
        return "FIST"
    return "NONE"


class SignalDetector:
    """OPEN -> TUCK -> FIST 순서가 제한 시간 안에 이어졌는지 확인한다."""

    def __init__(self):
        self.step, self.open_time = 0, 0.0
        self.pose, self.count = "NONE", 0

    def update(self, pose, now):
        self.count = self.count + 1 if pose == self.pose else 1
        self.pose = pose
        if now - self.open_time > time_limit:
            self.step = 0
        if self.count < hold_frames:
            return False

        if pose == "OPEN":
            self.step, self.open_time = 1, now
        elif pose == "TUCK" and self.step == 1:
            self.step = 2
        elif pose == "FIST":
            done = self.step == 2
            self.step = 0
            return done
        return False


# ==================== 3. 손 추적 (2장 L) ====================
class HandTracker:
    """Kalman Filter로 손목 위치를 예측해, 손이 잠깐 가려져도 같은 손인지 확인한다."""

    def __init__(self):
        self.lost = 999         # 손을 못 찾은 프레임 수

    def start(self, x, y):
        self.kalman = cv2.KalmanFilter(4, 2)     # 상태 [x, y, vx, vy], 측정 [x, y]
        self.kalman.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
        self.kalman.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        self.kalman.processNoiseCov = np.diag([1e-2, 1e-2, 5e-2, 5e-2]).astype(np.float32)
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32)
        self.kalman.errorCovPost = np.eye(4, dtype=np.float32)
        self.kalman.statePost = np.array([[x], [y], [0], [0]], dtype=np.float32)

    def update(self, wrist, max_dist):
        """(예측 위치, 새로운 손인지)를 돌려준다."""
        predicted = None
        if self.lost <= 15:
            state = self.kalman.predict()
            predicted = (float(state[0, 0]), float(state[1, 0]))

        if wrist is None:
            self.lost += 1
            return predicted, False

        is_new = predicted is None or np.hypot(wrist[0] - predicted[0],
                                               wrist[1] - predicted[1]) > max_dist
        if is_new:
            self.start(*wrist)
        else:
            self.kalman.correct(np.array([[wrist[0]], [wrist[1]]], dtype=np.float32))
        self.lost = 0
        return wrist, is_new


# ==================== 4. 사람 탐지 (4장) ====================
def calculate_iou(box1, box2):
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / max(area1 + area2 - inter, 1e-6)


def load_yolo():
    path = next((p for p in YOLO_MODELS if Path(p).exists()), None)
    if path is None:
        print("YOLO 모델이 없어 사람 탐지를 끕니다.")
        return None
    import torch
    from ultralytics import YOLO
    model = YOLO(path, task="detect")
    if path.endswith(".pt") and torch.cuda.is_available():
        model.to("cuda")
    print(f"YOLO 모델: {path}")
    return model


def detect_people(model, frame):
    result = model.predict(source=frame, conf=0.4, iou=0.5, classes=[0], verbose=False)[0]
    return [tuple(int(v) for v in box) for box in result.boxes.xyxy.cpu().numpy()]


def find_requester(people, wrist):
    """손목이 들어 있는 가장 작은 사람 박스를 신호를 보낸 사람으로 본다."""
    inside = [b for b in people if b[0] <= wrist[0] <= b[2] and b[1] <= wrist[1] <= b[3]]
    return min(inside, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)


def make_facts(people, requester, width):
    """탐지 결과를 Gemma에게 줄 문장으로 바꾼다."""
    if people is None:
        return "사람 탐지 결과 없음"
    facts = [f"탐지된 사람 수: {len(people)}명"]
    if requester:
        center = (requester[0] + requester[2]) / 2 / width
        side = "왼쪽" if center < 0.33 else "오른쪽" if center > 0.67 else "가운데"
        near = sum(b != requester and calculate_iou(b, requester) > 0.05 for b in people)
        facts.append(f"신호를 보낸 사람 위치: 화면 {side}")
        facts.append(f"신호를 보낸 사람과 겹쳐 보이는 사람: {near}명")
    return ", ".join(facts)


# ==================== 5. Gemma (5장) ====================
SYSTEM_PROMPT = """너는 CCTV 관제 직원을 돕는 AI야.
주어진 사진과 정보에서 확인되는 사실만 말해.
범죄 여부, 감정, 관계, 신원은 추측하지 마.
한국어로 짧게 대답해."""

EVENT_PROMPT = """구조 요청 손 신호가 감지됐어. 관제 직원에게 상황을 알려줘.

탐지 정보: {facts}

출력 형식:
상황: <사람들의 위치와 행동을 한두 문장>
확인할 점: <직원이 확인할 점 한 문장>"""

SUMMARY_PROMPT = """다음은 사용자와 AI의 이전 대화야.
이후 대화에서 필요한 중요한 정보만 두 문장 이내로 요약해줘.

대화:
{text}"""

TURNS = 2       # 그대로 기억할 최근 대화 수, 그 이전은 요약 (Summary Memory)


class GemmaWorker:
    """Gemma는 느리므로 별도 스레드에서 실행해 영상과 경고가 멈추지 않게 한다."""

    def __init__(self):
        from llama_cpp import Llama
        handler = None
        try:
            from llama_cpp.llama_chat_format import Gemma4ChatHandler
            handler = Gemma4ChatHandler(clip_model_path=GEMMA_MMPROJ, verbose=False)
        except (ImportError, ValueError) as e:
            print(f"사진 입력을 쓸 수 없어 탐지 정보만으로 설명합니다. ({e})")

        self.use_image = handler is not None
        self.llm = Llama(model_path=GEMMA_MODEL, chat_handler=handler, n_gpu_layers=-1,
                         n_ctx=2048, n_batch=32, n_ubatch=32, verbose=False)
        self.events = deque(maxlen=5)       # 최근 사건
        self.event_count = 0
        self.history = []                   # 최근 대화
        self.summary = ""                   # 오래된 대화의 요약
        self.text = "Gemma 준비 완료. 터미널에 질문을 입력할 수 있어요."
        self.busy = False
        self.jobs = queue.Queue()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def generate(self, messages, max_tokens=150):
        response = self.llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=0.2)
        return response["choices"][0]["message"]["content"].strip()

    def describe(self, event, frame):
        """사진과 YOLO 결과를 함께 넣어 상황을 설명한다."""
        prompt = EVENT_PROMPT.format(facts=event["facts"])
        system = {"role": "system", "content": SYSTEM_PROMPT}
        if self.use_image:
            _, buf = cv2.imencode(".jpg", cv2.resize(frame, (640, 360)))
            url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
            try:
                return self.generate([system, {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": prompt}]}])
            except (ValueError, RuntimeError) as e:
                self.use_image = False
                print(f"사진 입력 실패, 탐지 정보만 사용합니다. ({e})")
        return self.generate([system, {"role": "user", "content": prompt}])

    def answer(self, question):
        """사건 기록과 이전 대화를 Context로 넣어 질문에 답한다."""
        log = "\n".join(f"- {e['time']} / {e['facts']} / {e['text'][:150]}"
                        for e in self.events) or "없음"
        context = (f"{SYSTEM_PROMPT}\n\n현재 시각: {datetime.now():%Y-%m-%d %H:%M}\n"
                   f"오늘 실행 후 감지 횟수: {self.event_count}회\n최근 사건 기록:\n{log}")
        if self.summary:
            context += f"\n\n이전 대화 요약: {self.summary}"
        reply = self.generate([{"role": "system", "content": context}, *self.history,
                               {"role": "user", "content": question}])
        self.history += [{"role": "user", "content": question},
                         {"role": "assistant", "content": reply}]
        return reply

    def compress_history(self):
        """대화가 길어지면 오래된 부분을 요약으로 바꿔 Context Window를 아낀다."""
        if len(self.history) <= TURNS * 2:
            return
        old, self.history = self.history[:-TURNS * 2], self.history[-TURNS * 2:]
        text = f"이전 요약: {self.summary}\n" + "\n".join(
            f"{m['role']}: {m['content']}" for m in old)
        self.summary = self.generate(
            [{"role": "user", "content": SUMMARY_PROMPT.format(text=text)}], 100)

    def run(self):
        while (job := self.jobs.get()) is not None:
            kind, data, frame = job
            self.busy = True
            start = time.perf_counter()
            try:
                if kind == "event":
                    self.text = "상황 분석 중..."
                    data["text"] = self.text = self.describe(data, frame)
                    save_log(data, time.perf_counter() - start)
                else:
                    self.text = "답변 생성 중..."
                    self.text = f"Q. {data}\nA. {self.answer(data)}"
                print(f"\n{self.text}\n({time.perf_counter() - start:.1f}초)\n", flush=True)
                self.compress_history()
            except Exception as e:      # Gemma가 실패해도 감지는 계속되어야 한다
                self.text = "AI 응답 실패. 영상을 직접 확인하세요."
                print(f"Gemma 오류: {e}", flush=True)
                if kind == "event" and not data["text"]:
                    data["text"] = "AI 응답 실패"
                    save_log(data)
            self.busy = False

    def add_event(self, event, frame):
        self.events.append(event)
        self.event_count += 1
        self.jobs.put(("event", event, frame))

    def close(self):
        while not self.jobs.empty():
            self.jobs.get()
        self.jobs.put(None)
        self.thread.join()


# ==================== 6. 기록과 화면 ====================
def save_log(event, seconds=None):
    path = OUTPUT_DIR / "events.csv"
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["시간", "사진", "탐지 정보", "AI 설명", "AI 응답 시간(초)"])
        writer.writerow([event["time"], event["image"], event["facts"], event["text"],
                         "" if seconds is None else f"{seconds:.1f}"])


class TextPanel:
    """cv2.putText는 한글을 못 그리므로 PIL로 그린다. 글이 바뀔 때만 다시 그린다."""

    def __init__(self, height=170):
        self.height, self.key = height, None
        path = subprocess.run(["fc-match", "-f", "%{file}", ":lang=ko"],
                              capture_output=True, text=True).stdout
        self.font = ImageFont.truetype(path, 24)

    def draw(self, text, width):
        if self.key != (text, width):
            self.key = (text, width)
            image = Image.new("RGB", (width, self.height), (30, 30, 30))
            draw = ImageDraw.Draw(image)
            lines = []
            for paragraph in text.split("\n"):
                line = ""
                for char in paragraph:
                    if draw.textlength(line + char, font=self.font) > width - 40:
                        lines.append(line)
                        line = ""
                    line += char
                lines.append(line)
            for i, line in enumerate(lines[:5]):
                draw.text((20, 8 + i * 31), line, font=self.font, fill=(255, 255, 255))
            self.image = np.array(image)
        return self.image


def read_question():
    """터미널에 입력된 줄이 있을 때만 읽는다. (영상이 멈추지 않음)"""
    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip()
    return ""


# ==================== 7. 메인 ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", help="USB 캠 번호 또는 영상 파일 (없으면 CSI 캠)")
    parser.add_argument("--no-llm", action="store_true", help="Gemma 끄기")
    parser.add_argument("--no-yolo", action="store_true", help="사람 탐지 끄기")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    base_option = python.BaseOptions(model_asset_path=HAND_MODEL)
    options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=1)
    hand_detector = vision.HandLandmarker.create_from_options(options)
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    yolo = None if args.no_yolo else load_yolo()
    gemma = None
    if not args.no_llm:
        print("Gemma를 불러오는 중입니다...")
        try:
            gemma = GemmaWorker()
        except Exception as e:
            print(f"Gemma를 불러오지 못해 감지만 실행합니다. ({e})")

    if args.source is None:
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다. sudo systemctl restart nvargus-daemon 후 다시 실행하세요.")

    signal, tracker, panel = SignalDetector(), HandTracker(), TextPanel()
    recent = deque(maxlen=6)        # 가장 선명한 사진을 고를 최근 프레임
    trail = deque(maxlen=12)        # 잔상 사진용 (5프레임 간격, 약 2초)
    people = None                   # None: 아직 탐지 전
    alert_time, displayed_fps, index = -cooldown, 0.0, 0

    while True:
        start_time = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # 전처리
        if args.source is None:
            frame = cv2.flip(frame, 0)      # 수업용 CSI 캠은 위아래가 뒤집혀 있음
        frame, enhanced = enhance_dark(frame)
        h, w = frame.shape[:2]
        now = time.monotonic()
        recent.append(frame)
        if index % 5 == 0:
            trail.append(frame)

        # 사람 탐지 (Gemma가 GPU를 쓰는 동안은 쉰다)
        if yolo and index % yolo_interval == 0 and not (gemma and gemma.busy):
            people = detect_people(yolo, frame)
        index += 1

        # 손 탐지와 추적
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        hand = result.hand_landmarks[0] if result.hand_landmarks else None
        points = [(int(p.x * w), int(p.y * h)) for p in hand] if hand else None
        position, is_new = tracker.update(points[0] if points else None, max_dist=w * 0.25)
        if is_new:
            signal = SignalDetector()       # 다른 손이면 순서를 처음부터
        pose = classify(hand, points) if hand else "NONE"
        requester = find_requester(people or [], position) if position else None

        # 구조 신호 감지
        if signal.update(pose, now) and now - alert_time > cooldown:
            alert_time = now
            stamp = datetime.now()
            name = f"{stamp:%Y%m%d_%H%M%S}"
            best = max(recent, key=sharpness)
            event = {"time": f"{stamp:%Y-%m-%d %H:%M:%S}", "image": f"{name}.jpg",
                     "facts": make_facts(people, requester, w), "text": ""}
            print(f"[경고] 구조 신호 감지! {event['time']} / {event['facts']}", flush=True)
            cv2.imwrite(str(OUTPUT_DIR / f"{name}.jpg"), best)
            cv2.imwrite(str(OUTPUT_DIR / f"{name}_trail.jpg"), motion_trail(list(trail)))
            if gemma:
                gemma.add_event(event, best)
            else:
                save_log(event)

        # 터미널 질문
        question = read_question()
        if question and gemma:
            gemma.jobs.put(("question", question, None))

        # 화면 표시
        view = frame.copy()
        for box in people or []:
            color = (0, 0, 255) if box == requester else (0, 255, 0)
            cv2.rectangle(view, box[:2], box[2:], color, 2)
        if points:
            for c in connections:
                cv2.line(view, points[c.start], points[c.end], (0, 255, 0), 2)
            for point in points:
                cv2.circle(view, point, 4, (255, 0, 0), -1)
        elif position:                      # 손이 가려졌을 때 예측 위치
            cv2.circle(view, (int(position[0]), int(position[1])), 20, (0, 165, 255), 3)

        fps = 1.0 / (time.perf_counter() - start_time)
        displayed_fps = fps if displayed_fps == 0 else 0.9 * displayed_fps + 0.1 * fps
        status = (f"FPS: {displayed_fps:.1f}  People: {'-' if people is None else len(people)}  "
                  f"{pose}  step {signal.step}/3{'  CLAHE' if enhanced else ''}")
        cv2.putText(view, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if now - alert_time < 5:
            cv2.rectangle(view, (0, 0), (w - 1, h - 1), (0, 0, 255), 16)
            cv2.putText(view, "HELP SIGNAL DETECTED", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        if gemma:
            view = np.vstack((view, panel.draw(gemma.text, w)))
        cv2.imshow("Help Signal", view)

    hand_detector.close()
    cap.release()
    cv2.destroyAllWindows()
    if gemma:
        print("Gemma를 마무리하는 중입니다...")
        gemma.close()


if __name__ == "__main__":
    main()
