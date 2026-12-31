"""무언의 구조 신호 감지 + 상황 설명 시스템 (최종 프로젝트)

카메라 -> 밝기 보정 -> 손 인식 -> 동작 순서 확인 -> 경고
                    -> 사람 탐지(YOLO) -> Gemma가 상황 설명, 질문에 답변
마이크 -> Whisper(STT) -> Gemma + 현재 화면 -> Piper(TTS) -> 스피커

실행 (vision-llm 폴더에서):
  python help_voice.py                      # 전체 기능
  python help_voice.py --mic plughw:2,0     # 마이크 번호 지정 (arecord -l 로 확인)
  python help_voice.py --no-voice           # 스피커, 마이크 없이
  python help_voice.py --no-llm             # Gemma 없이 감지만
  python help_voice.py --source 0           # USB 캠, 노트북 웹캠 (Windows에서도 실행 가능)
종료: 영상 창에서 q
질문: 영상 창에서 v를 누르고 5초 안에 말하기 (예: 지금 무슨 상황이야?)
      또는 터미널에 입력하고 Enter
확인: 경고가 울린 뒤 영상 창에서 y(확인됨, 사건 영상 재생) 또는 n(오작동) -> src/output/events/checks.csv
영상: 신호 10초 전부터 5초 후까지 사건 사진과 같은 이름의 mp4로 저장 (소리 없음)
화면: Scene CCTV(현장 영상만), Control Tower(감지 결과, 위험 감지, Gemma, y/n)
      카메라는 한 대이고, 키는 두 창 어디에서 눌러도 된다

스피커와 마이크는 관제실에 둔다. 현장에서 소리가 나면 신호를 보낸 사람이 위험해질 수 있다.
"""
import argparse
import base64
import csv
import queue
import re
import select
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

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

# 음성 (6장 C)
MIC_DEVICE = "plughw:3,0"           # arecord -l 로 확인한 card, device 번호
RECORD_SECONDS = 5
WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
PIPER_PYTHON = ".piper_venv/bin/python"
WINDOWS = sys.platform == "win32"
if WINDOWS:                         # 노트북에서 시험할 때의 실행 파일 위치
    WHISPER_PATH = str(Path("whisper.cpp/Release/whisper-cli.exe").absolute())
    PIPER_PYTHON = str(Path(".piper_venv/Scripts/python.exe").absolute())
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"
AUDIO_DIR = Path("src/audio")
ALERT_TEXT = "구조 신호가 감지됐습니다. 화면을 확인하세요."
REMIND_TEXT = "확인하지 않은 구조 신호가 있습니다"

open_angle = 150      # 이 각도 이상이면 편 손가락
fold_angle = 120      # 이 각도 이하면 접은 손가락
hold_frames = 3       # 같은 손 모양이 이만큼 이어져야 인정
time_limit = 3.0      # 손바닥을 편 뒤 이 시간(초) 안에 끝내야 함
cooldown = 10.0       # 경고 후 다시 경고하기까지의 간격(초)
remind_after = 15.0   # 경고 후 이 시간(초) 동안 확인하지 않으면 다시 알림
clip_before, clip_after = 10.0, 5.0     # 사건 영상에 담을 신호 전, 후 시간(초)
clip_fps, clip_size = 10, (640, 360)    # 사건 영상의 초당 장수와 크기
REPLAY_WINDOW = "Event Replay"          # 사건 영상을 재생하는 창
SCENE_WINDOW, TOWER_WINDOW = "Scene CCTV", "Control Tower"      # 현장 화면, 감지탑 화면
SCENE_SIZE, TOWER_SIZE = (560, 800), (960, 800)     # 창의 최대 (가로, 세로), 마우스로 조절 가능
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


def classify(hand, points, aspect):
    """OPEN(손바닥), TUCK(엄지 접음), FIST(감싸 쥠), NONE(그 외)"""
    # landmark는 가로, 세로가 모두 0~1이라 16:9 화면에서는 각도가 찌그러진다.
    # 가로에 화면 비율(가로/세로)을 곱해 실제 모양으로 되돌린다.
    hand = [SimpleNamespace(x=p.x * aspect, y=p.y, z=p.z * aspect) for p in hand]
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


def get_side(box, width):
    center = (box[0] + box[2]) / 2 / width
    return "왼쪽" if center < 0.33 else "오른쪽" if center > 0.67 else "가운데"


def make_scene(people, width):
    """질문을 받은 순간의 화면을 문장으로 바꾼다. (6장 A)"""
    if people is None:
        return "사람 탐지 결과 없음"
    if not people:
        return "탐지된 사람 없음"
    sides = ", ".join(get_side(b, width) for b in sorted(people))
    return f"탐지된 사람 {len(people)}명 (위치: {sides})"


def make_facts(people, requester, width):
    """탐지 결과를 Gemma에게 줄 문장으로 바꾼다."""
    if people is None:
        return "사람 탐지 결과 없음"
    facts = [f"탐지된 사람 수: {len(people)}명"]
    if requester:
        near = sum(b != requester and calculate_iou(b, requester) > 0.05 for b in people)
        facts.append(f"신호를 보낸 사람 위치: 화면 {get_side(requester, width)}")
        facts.append(f"신호를 보낸 사람과 겹쳐 보이는 사람: {near}명")
    return ", ".join(facts)


def make_brief(people, requester):
    """직원에게 들려줄 상황 문장. 사람 수를 틀리지 않도록 Gemma가 아니라 코드가 만든다."""
    def count(n):
        return f"{('한', '두', '세', '네')[n - 1]} 명" if n <= 4 else f"{n}명"

    if not people:
        return "구조 요청 신호가 감지됐습니다."
    if requester is None:                   # 신호를 보낸 사람을 박스와 연결하지 못했을 때
        return f"구조 요청 신호가 감지됐고 화면에 {count(len(people))}이 있습니다."
    others = len(people) - 1
    near = sum(b != requester and calculate_iou(b, requester) > 0.05 for b in people)
    if near:
        return f"구조 요청을 보낸 사람 외 {count(near)}이 겹쳐 있습니다."
    if others:
        return f"구조 요청을 보낸 사람 외 {count(others)}이 더 있습니다."
    return "구조 요청을 보낸 사람이 혼자 있습니다."


# ==================== 5. 음성 (6장 C) ====================
class Voice:
    """소리를 내고 듣는 동안 영상이 멈추지 않도록 별도 스레드에서 실행한다."""

    def __init__(self, mic):
        self.mic = mic
        self.status = ""                    # 화면에 보여줄 마이크 상태
        self.recording = False
        self.turn, self.process = 0, None
        self.lock = threading.Lock()        # 녹음과 재생이 겹치지 않게 한다
        self.texts, self.questions = queue.Queue(), queue.Queue()
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)

        self.can_listen = self.check("마이크", WHISPER_PATH, WHISPER_MODEL)
        self.can_speak = self.check("스피커", PIPER_PYTHON, PIPER_MODEL)
        if self.can_speak:
            # 경고는 바로 나와야 하므로 음성 파일을 미리 만들어 둔다
            self.can_speak = self.synthesize(ALERT_TEXT, AUDIO_DIR / "alert.wav")
            threading.Thread(target=self.speak_loop, daemon=True).start()

    @staticmethod
    def check(name, *paths):
        missing = [p for p in paths if not Path(p).exists()]
        if missing:
            print(f"{name} 기능을 끕니다. 없는 파일: {', '.join(missing)}")
        return not missing

    # ----- 스피커 (TTS) -----
    def execute(self, command):
        """명령을 실행하고 성공했는지 돌려준다. stop()으로 중간에 멈출 수 있다."""
        self.process = subprocess.Popen(command, stdout=subprocess.DEVNULL)
        return self.process.wait() == 0

    def play(self, path):
        if WINDOWS:                         # Windows에는 aplay가 없어 Python으로 재생한다
            return self.execute([sys.executable, "-c", "import sys, winsound; "
                                 "winsound.PlaySound(sys.argv[1], winsound.SND_FILENAME)", path])
        return self.execute(["aplay", "-q", path])

    def synthesize(self, text, path):
        return self.execute([PIPER_PYTHON, "-m", "piper", "-m", PIPER_MODEL,
                             "-f", str(path), "--", text])

    def say(self, text):
        text = " ".join(re.sub(r"[*#`_<>]", "", text).split())
        if self.can_speak and text:
            self.texts.put((self.turn, text))

    def alert(self):
        """하던 말을 멈추고 경고부터 말한다."""
        self.stop()
        self.say(ALERT_TEXT)

    def stop(self):
        self.turn += 1                      # 이전에 넣은 말은 모두 취소된다
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def speak_loop(self):
        while True:
            turn, text = self.texts.get()
            path = AUDIO_DIR / ("alert.wav" if text == ALERT_TEXT else "response.wav")
            try:
                if turn != self.turn or (text != ALERT_TEXT and not self.synthesize(text, path)):
                    continue
                with self.lock:
                    if turn == self.turn:
                        self.play(str(path))
            except OSError as e:
                print(f"스피커 오류: {e}", flush=True)

    # ----- 마이크 (STT) -----
    def listen(self):
        if self.can_listen and not self.recording:
            self.stop()                     # 스피커 소리가 녹음되지 않게 한다
            self.recording = True
            threading.Thread(target=self.speech_to_text, daemon=True).start()

    def record(self, path):
        if WINDOWS:                         # Windows에는 arecord가 없어 기본 마이크로 녹음한다
            import sounddevice as sd
            audio = sd.rec(RECORD_SECONDS * 16000, samplerate=16000, channels=1, dtype="int16")
            sd.wait()
            with wave.open(path, "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(audio.tobytes())
            return
        subprocess.run(["pasuspender", "--", "arecord", "-q", "-D", self.mic,
                        "-f", "S16_LE", "-r", "16000", "-c", "1",
                        "-d", str(RECORD_SECONDS), path], check=True)

    def speech_to_text(self):
        path = str(AUDIO_DIR / "input.wav")
        try:
            with self.lock:
                self.status = f"듣는 중... {RECORD_SECONDS}초 안에 말씀하세요."
                self.record(path)
            self.status = "음성을 글자로 바꾸는 중..."
            result = subprocess.run([WHISPER_PATH, "-m", WHISPER_MODEL, "-f", path,
                                     "-l", "ko", "--no-timestamps"],
                                    encoding="utf-8", errors="replace",
                                    capture_output=True, check=True)
            # 말이 없으면 Whisper가 [음악] 같은 표시를 내보내므로 지운다
            text = " ".join(re.sub(r"\[.*?\]|\(.*?\)", "", result.stdout).split())
            if text:
                self.questions.put(text)
            else:
                self.status = "잘 듣지 못했어요. v를 누르고 다시 말씀하세요."
                time.sleep(2)
        except Exception as e:              # 마이크가 실패해도 감지는 계속되어야 한다
            print(f"마이크 오류: {e}", flush=True)
            self.status = "마이크 오류. 마이크 연결과 장치 번호를 확인하세요."
            time.sleep(2)
        self.status, self.recording = "", False

    def get_question(self):
        return "" if self.questions.empty() else self.questions.get()


# ==================== 6. Gemma (5장, 6장 B) ====================
SYSTEM_PROMPT = """너는 CCTV 관제 직원을 돕는 AI야.
주어진 사진과 정보에서 확인되는 사실만 말해.
범죄 여부, 감정, 관계, 신원은 추측하지 마.
사람 수는 탐지 정보의 숫자를 그대로 말해.
"탐지된 사람", "탐지 정보" 같은 딱딱한 말은 쓰지 말고, 직원에게 말하듯 자연스러운 존댓말로 해.
음성으로 읽을 수 있게 기호나 목록 없이 한국어 두 문장 이내로 대답해."""

EVENT_PROMPT = """구조 요청 손 신호가 감지됐어. 관제 직원에게 아래 두 문장을 그대로 말해줘. 다른 말은 붙이지 마.

{brief} 위험한 상황일 수 있으니 확인해 주세요."""

SUMMARY_PROMPT = """다음은 사용자와 AI의 이전 대화야.
이후 대화에서 필요한 중요한 정보만 두 문장 이내로 요약해줘.

대화:
{text}"""

TURNS = 2       # 그대로 기억할 최근 대화 수, 그 이전은 요약 (Summary Memory)


class GemmaWorker:
    """Gemma는 느리므로 별도 스레드에서 실행해 영상과 경고가 멈추지 않게 한다."""

    def __init__(self, say):
        from llama_cpp import Llama
        self.say = say                      # 완성된 문장을 스피커로 보내는 함수
        handler = None
        try:
            from llama_cpp.llama_chat_format import Gemma4ChatHandler
            handler = Gemma4ChatHandler(clip_model_path=GEMMA_MMPROJ, verbose=False)
        except (ImportError, ValueError) as e:
            print(f"사진 입력을 쓸 수 없어 탐지 정보만으로 설명합니다. ({e})")

        self.use_image = handler is not None
        self.llm = Llama(model_path=GEMMA_MODEL, chat_handler=handler, n_gpu_layers=-1,
                         n_ctx=2048, n_batch=32, n_ubatch=32, verbose=False)
        self.events = deque(maxlen=3)       # 최근 사건
        self.event_count = 0
        self.history = []                   # 최근 대화
        self.summary = ""                   # 오래된 대화의 요약
        self.text = "Gemma 준비 완료. v를 누르고 말하거나 터미널에 질문을 입력하세요."
        self.busy = False
        self.jobs = queue.Queue()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def generate(self, messages, max_tokens=150):
        response = self.llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=0.2)
        return response["choices"][0]["message"]["content"].strip()

    def ask(self, system, prompt, frame):
        """사진과 글을 함께 넣어 답을 받는다. 사진을 쓸 수 없으면 글만 사용한다."""
        content = prompt
        if self.use_image:
            _, buf = cv2.imencode(".jpg", cv2.resize(frame, (640, 360)))
            url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
            content = [{"type": "image_url", "image_url": {"url": url}},
                       {"type": "text", "text": prompt}]
        try:
            return self.generate([{"role": "system", "content": system}, *self.history,
                                  {"role": "user", "content": content}])
        except (ValueError, RuntimeError) as e:
            if self.history:                # Context Window가 가득 찼을 수 있으므로 비운다
                self.history, self.summary = [], ""
            elif self.use_image:
                self.use_image = False
                print(f"사진 입력 실패, 탐지 정보만 사용합니다. ({e})")
            else:
                raise
            return self.ask(system, prompt, frame)

    def describe(self, event, frame):
        """사진과 YOLO 결과를 함께 넣어 상황을 설명한다."""
        history, self.history = self.history, []        # 이전 대화는 빼고 사건만 본다
        try:
            return self.ask(SYSTEM_PROMPT, EVENT_PROMPT.format(brief=event["brief"]), frame)
        finally:
            self.history = history

    def answer(self, question, scene, frame):
        """현재 화면, 사건 기록, 이전 대화를 Context로 넣어 질문에 답한다."""
        log = "\n".join(f"- {e['time']} / 신호를 보낸 사람은 1명 / {e['brief']} / {e['facts']}"
                        for e in self.events) or "없음"
        context = (f"{SYSTEM_PROMPT}\n\n현재 시각: {datetime.now():%Y-%m-%d %H:%M}\n"
                   f"지금 화면: {scene.replace('탐지된 ', '')}\n"
                   f"오늘 실행 후 구조 신호 감지 횟수: {self.event_count}회\n"
                   f"지난 사건 기록:\n{log}")
        if self.summary:
            context += f"\n\n이전 대화 요약: {self.summary}"
        prompt = question
        if self.events and re.search("상황|위험|무슨 일", question):     # 최근 사건을 빠뜨리지 않게 한다
            prompt += ("\n\n다음 문장을 그대로 넣어서 대답해: "
                       f"{self.events[-1]['brief']} 위험한 상황일 수 있으니 확인해 주세요.")
        reply = self.ask(context, prompt, frame)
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
                    self.say(self.text)
                    save_log(data, time.perf_counter() - start)
                else:
                    question, scene = data
                    self.text = f"Q. {question}\n답변 생성 중..."
                    reply = self.answer(question, scene, frame)
                    self.text = f"Q. {question}\nA. {reply}"
                    self.say(reply)
                print(f"\n{self.text}\n({time.perf_counter() - start:.1f}초)\n", flush=True)
                self.compress_history()
            except Exception as e:      # Gemma가 실패해도 감지는 계속되어야 한다
                self.text = "AI 응답 실패. 영상을 직접 확인하세요."
                self.say(self.text)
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


# ==================== 7. 기록과 화면 ====================
def save_log(event, seconds=None):
    path = OUTPUT_DIR / "events.csv"
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["시간", "사진", "탐지 정보", "AI 설명", "AI 응답 시간(초)"])
        writer.writerow([event["time"], event["image"], event["facts"], event["text"],
                         "" if seconds is None else f"{seconds:.1f}"])


def save_check(event, result):
    """직원의 확인 결과를 checks.csv에 남기고, 저장했는지 돌려준다."""
    path = OUTPUT_DIR / "checks.csv"
    try:
        if path.exists():                   # 사진 이름으로 적던 예전 기록은 따로 보관한다
            with path.open(encoding="utf-8-sig") as f:
                is_old = f.readline().startswith("시간,사진")
            if is_old:
                path.rename(OUTPUT_DIR / "checks_photo.csv")
        is_new = not path.exists()
        with path.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(["시간", "영상", "결과"])
            writer.writerow([event["time"], event["video"], result])
    except OSError as e:                    # 엑셀로 열어 두면 저장할 수 없다. 감지는 계속한다
        print(f"확인 결과 저장 실패. checks.csv를 닫고 다시 누르세요. ({e})", flush=True)
        return False
    print(f"[확인] {event['time']} / {event['video']} / {result}", flush=True)
    return True


# ----- 사건 영상 -----
def fit_frame(frame, size):
    """화면 비율을 지키며 줄이고 남는 곳은 검게 채운다."""
    h, w = frame.shape[:2]
    scale = min(size[0] / w, size[1] / h)
    small = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    x, y = (size[0] - small.shape[1]) // 2, (size[1] - small.shape[0]) // 2
    output = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    output[y:y + small.shape[0], x:x + small.shape[1]] = small
    return output


def open_writer(path):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), clip_fps, clip_size)
    if not writer.isOpened() and not WINDOWS:       # FFmpeg 없이 빌드된 Jetson의 OpenCV
        writer = cv2.VideoWriter("appsrc ! videoconvert ! x264enc speed-preset=ultrafast ! "
                                 f"h264parse ! mp4mux ! filesink location={path}",
                                 cv2.CAP_GSTREAMER, 0, clip_fps, clip_size)
    if not writer.isOpened():
        raise RuntimeError("mp4를 만들 수 없는 OpenCV입니다.")
    return writer


class ClipRecorder:
    """최근 영상을 JPEG로 메모리에만 두었다가, 사건이 나면 별도 스레드에서 mp4로 저장한다."""

    def __init__(self):
        self.recent, self.next_time = deque(), 0.0      # (시각, JPEG)
        self.active = []                    # 신호 후 5초를 아직 모으는 사건: (사건, 신호 시각, 프레임들)
        self.jobs = queue.Queue()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def add(self, frame, now):
        """매 프레임 부른다. 초당 10장만 남기고, 다 모인 사건은 저장을 맡긴다."""
        if now >= self.next_time:
            self.next_time = max(self.next_time, now - 1 / clip_fps) + 1 / clip_fps
            sample = (now, cv2.imencode(".jpg", fit_frame(frame, clip_size),
                                        [cv2.IMWRITE_JPEG_QUALITY, 80])[1])
            self.recent.append(sample)
            for clip in self.active:
                clip[2].append(sample)
        while self.recent and self.recent[0][0] < now - clip_before:
            self.recent.popleft()
        while self.active and now >= self.active[0][1] + clip_after:
            self.jobs.put(self.active.pop(0))

    def start(self, event, now):
        event["clip"] = "saving"            # saving -> ready 또는 failed
        self.active.append((event, now, list(self.recent)))

    def run(self):
        while (job := self.jobs.get()) is not None:
            event, _, samples = job
            path = OUTPUT_DIR / event["video"]
            try:
                self.save(path, samples)
                event["clip"] = "ready"
                print(f"[영상] 저장 완료: {path}", flush=True)
            except Exception as e:          # 영상 저장에 실패해도 감지는 계속되어야 한다
                event["clip"] = "failed"
                print(f"사건 영상 저장 실패: {e}", flush=True)

    @staticmethod
    def save(path, samples):
        """카메라가 느려져도 재생 속도가 실제와 같도록 시각에 맞춰 프레임을 고른다."""
        temp = path.with_name(f"{path.stem}_saving.mp4")        # 다 쓴 뒤에 진짜 이름으로 바꾼다
        writer = open_writer(temp.as_posix())
        start, i, image = samples[0][0], 0, cv2.imdecode(samples[0][1], cv2.IMREAD_COLOR)
        for n in range(round((samples[-1][0] - start) * clip_fps) + 1):
            last = i
            while i + 1 < len(samples) and samples[i + 1][0] <= start + (n + 0.5) / clip_fps:
                i += 1
            if i != last:
                image = cv2.imdecode(samples[i][1], cv2.IMREAD_COLOR)
            writer.write(image)
        writer.release()
        if not temp.exists() or temp.stat().st_size == 0:
            raise RuntimeError("빈 파일이 만들어졌습니다.")
        temp.replace(path)

    def close(self):
        """모으던 사건은 지금까지의 영상만이라도 저장하고 끝낸다."""
        for job in self.active:
            self.jobs.put(job)
        self.jobs.put(None)
        self.thread.join()


class ClipPlayer:
    """영상은 별도 스레드에서 읽고, 창에 그리는 일만 메인 루프에서 한다."""

    def __init__(self):
        self.waiting = None                 # 저장이 끝나면 재생할 사건
        self.turn, self.frame, self.done = 0, None, False
        self.is_open, self.can_check = False, False
        self.thread = None

    def request(self, event):
        self.stop()
        self.waiting = event

    def stop(self):
        self.turn += 1                      # 이전 재생 스레드는 스스로 끝난다
        self.waiting, self.frame, self.done = None, None, False

    def play(self, turn, event):
        cap = cv2.VideoCapture((OUTPUT_DIR / event["video"]).as_posix())
        next_time = time.perf_counter()
        count = 0
        while turn == self.turn:
            ret, frame = cap.read()
            if not ret:
                break
            count += 1
            cv2.putText(frame, f"REPLAY  {event['time'][-8:]}  {count / clip_fps:.1f}s", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if turn == self.turn:
                self.frame = frame
            next_time += 1 / clip_fps
            time.sleep(max(0.0, next_time - time.perf_counter()))
        cap.release()
        if count == 0:
            print(f"사건 영상을 열 수 없습니다: {event['video']}", flush=True)
        if turn == self.turn:
            self.done = True

    def update(self):
        """메인 루프에서 매번 부른다. 기다리지 않고 바로 돌아온다."""
        if self.waiting and self.waiting["clip"] != "saving":
            event, self.waiting = self.waiting, None
            if event["clip"] == "ready":
                self.thread = threading.Thread(target=self.play, args=(self.turn, event), daemon=True)
                self.thread.start()
        if self.is_open and self.can_check and cv2.getWindowProperty(
                REPLAY_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            self.is_open = False            # 직원이 X를 눌러 재생 창을 닫았다
            if self.waiting is None:
                self.stop()
        frame, self.frame = self.frame, None
        if frame is not None:
            if not self.is_open:
                open_window(REPLAY_WINDOW, frame, (560, 400), 10, 500)
            cv2.imshow(REPLAY_WINDOW, frame)
            if not self.is_open:            # 창이 닫혔는지 알 수 없는 환경에서는 확인하지 않는다
                self.is_open = True
                self.can_check = cv2.getWindowProperty(REPLAY_WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        elif self.done:
            self.done = False
            if self.is_open:
                self.is_open = False
                cv2.destroyWindow(REPLAY_WINDOW)

    def close(self):
        self.stop()
        if self.thread:
            self.thread.join()


KOREAN_FONTS = ("C:/Windows/Fonts/malgun.ttf",                   # Windows
                "/System/Library/Fonts/AppleSDGothicNeo.ttc")    # Mac


class TextPanel:
    """cv2.putText는 한글을 못 그리므로 PIL로 그린다. 글이 바뀔 때만 다시 그린다."""

    def __init__(self, height=170):
        self.height, self.key = height, None
        path = next((p for p in KOREAN_FONTS if Path(p).exists()), None)
        if path is None:                    # Linux(Jetson)는 설치된 한글 글꼴을 찾는다
            path = subprocess.run(["fc-match", "-f", "%{file}", ":lang=ko"],
                                  capture_output=True, text=True).stdout
        self.font = ImageFont.truetype(path, 24)

    def draw(self, text, width, color=(30, 30, 30)):       # color는 OpenCV와 같은 BGR
        if self.key != (text, width, color):
            self.key = (text, width, color)
            image = Image.new("RGB", (width, self.height), color)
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


def draw_scene(frame):
    """현장 CCTV 화면. 신호를 보낸 사람이 위험해지지 않게 감지 결과는 표시하지 않는다."""
    view = frame.copy()
    h = view.shape[0]
    cv2.circle(view, (30, 30), 9, (0, 0, 255), -1)
    for text, org in (("REC  CAM 01", (50, 38)), (f"{datetime.now():%Y-%m-%d %H:%M:%S}", (20, h - 20))):
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return view


def open_window(name, view, max_size, x, y=20):
    """창을 화면에 맞는 크기로 열어 나란히 놓는다."""
    h, w = view.shape[:2]
    scale = min(max_size[0] / w, max_size[1] / h)
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, int(w * scale), int(h * scale))
    cv2.moveWindow(name, x, y)


def read_question():
    """터미널에 입력된 줄이 있을 때만 읽는다. (영상이 멈추지 않음)"""
    if not sys.stdin.isatty():
        return ""
    if sys.platform == "win32":             # Windows는 select로 키보드를 확인할 수 없다
        import msvcrt
        ready = msvcrt.kbhit()
    else:
        ready = select.select([sys.stdin], [], [], 0)[0]
    return sys.stdin.readline().strip() if ready else ""


# ==================== 8. 메인 ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0" if WINDOWS else None, help="USB 캠 번호 또는 영상 파일 (없으면 CSI 캠)")
    parser.add_argument("--no-llm", action="store_true", help="Gemma 끄기")
    parser.add_argument("--no-yolo", action="store_true", help="사람 탐지 끄기")
    parser.add_argument("--no-voice", action="store_true", help="스피커, 마이크 끄기")
    parser.add_argument("--mic", default=MIC_DEVICE, help="마이크 장치 (예: plughw:2,0)")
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
    voice = None if args.no_voice else Voice(args.mic)
    gemma = None
    if not args.no_llm:
        print("Gemma를 불러오는 중입니다...")
        try:
            gemma = GemmaWorker(voice.say if voice else lambda text: None)
        except Exception as e:
            print(f"Gemma를 불러오지 못해 감지만 실행합니다. ({e})")

    if args.source is None:
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다. CSI 캠은 sudo systemctl restart nvargus-daemon 후 다시, "
              "웹캠은 --source 1 로 실행해 보세요.")

    signal, tracker, panel = SignalDetector(), HandTracker(), TextPanel()
    banner, opened = TextPanel(48), False       # 감지탑 맨 위의 상태 표시줄, 창을 열었는지
    recent = deque(maxlen=6)        # 가장 선명한 사진을 고를 최근 프레임
    trail = deque(maxlen=12)        # 잔상 사진용 (5프레임 간격, 약 2초)
    people = None                   # None: 아직 탐지 전
    notice = "Gemma 꺼짐. v를 누르고 말하면 마이크를 시험할 수 있어요."
    alert_time, displayed_fps, index = -cooldown, 0.0, 0
    unchecked = deque()             # 아직 확인하지 않은 사건 (가장 최근 것부터 y, n으로 처리)
    recorder, player, last_event = ClipRecorder(), ClipPlayer(), None
    saved, saved_time = "", 0.0     # y, n을 누른 결과를 잠시 화면에 보여준다

    while True:
        start_time = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("v") and voice:
            voice.listen()
        if key == ord("y") and last_event:  # 모두 확인한 뒤에는 기록 없이 마지막 영상만 다시 본다
            player.request(unchecked[-1]["event"] if unchecked else last_event)
        if key in (ord("y"), ord("n")) and unchecked:
            if save_check(unchecked[-1]["event"], "확인됨" if key == ord("y") else "오작동"):
                unchecked.pop()
                saved = "SAVED: CONFIRMED" if key == ord("y") else "SAVED: FALSE ALARM"
            else:
                saved = "SAVE FAILED: close checks.csv and press again"
            saved_time = time.monotonic()

        # 전처리
        if args.source is None:
            frame = cv2.flip(frame, 0)      # 수업용 CSI 캠은 위아래가 뒤집혀 있음
        scene = draw_scene(frame)           # 보정하기 전의 현장 영상
        frame, enhanced = enhance_dark(frame)
        h, w = frame.shape[:2]
        now = time.monotonic()
        recent.append(frame)
        recorder.add(frame, now)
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
        pose = classify(hand, points, w / h) if hand else "NONE"
        requester = find_requester(people or [], position) if position else None

        # 구조 신호 감지
        if signal.update(pose, now) and now - alert_time > cooldown:
            alert_time = now
            stamp = datetime.now()
            name = f"{stamp:%Y%m%d_%H%M%S}"
            best = max(recent, key=sharpness)
            event = {"time": f"{stamp:%Y-%m-%d %H:%M:%S}", "image": f"{name}.jpg",
                     "video": f"{name}.mp4",
                     "facts": make_facts(people, requester, w),
                     "brief": make_brief(people, requester), "text": ""}
            print(f"[경고] 구조 신호 감지! {event['time']} / {event['facts']}", flush=True)
            if voice:
                voice.alert()
            cv2.imwrite(str(OUTPUT_DIR / f"{name}.jpg"), best)
            cv2.imwrite(str(OUTPUT_DIR / f"{name}_trail.jpg"), motion_trail(list(trail)))
            if gemma:
                gemma.add_event(event, best)
            else:
                save_log(event)
            recorder.start(event, now)
            last_event = event
            unchecked.append({"event": event, "time": now, "reminded": False})

        # 확인하지 않은 사건은 한 번 더 알린다
        for item in unchecked:
            if not item["reminded"] and now - item["time"] >= remind_after:
                item["reminded"] = True
                print(f"[미확인] {REMIND_TEXT} ({item['event']['time']})", flush=True)
                if voice:
                    voice.say(REMIND_TEXT)

        # 터미널이나 마이크로 받은 질문을 지금 화면과 함께 Gemma에게 넘긴다
        question = read_question() or (voice.get_question() if voice else "")
        if question and gemma:
            if yolo and not gemma.busy:
                people = detect_people(yolo, frame)
            gemma.jobs.put(("question", (question, make_scene(people, w)), frame))
        elif question and voice:            # Gemma가 꺼져 있으면 탐지 정보만 말한다
            reply = make_scene(people, w)
            notice = f"Q. {question}\nA. {reply} (Gemma 꺼짐)"
            print(notice, flush=True)
            voice.say(reply)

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
        if unchecked:
            guide = "y: confirm  n: false alarm"
            if len(unchecked) > 1:          # 여러 건이면 지금 처리할 사건의 시각과 남은 수
                guide += f"  [{unchecked[-1]['event']['time'][-8:]}, {len(unchecked)} left]"
            cv2.putText(view, guide, (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if saved and now - saved_time < 4:
            cv2.putText(view, saved, (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        if player.waiting:
            cv2.putText(view, "VIDEO: saving, will play soon", (20, 215),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        player.update()

        if gemma or voice:
            text = (voice and voice.status) or (gemma.text if gemma else notice)
            view = np.vstack((view, panel.draw(text, w)))
        if unchecked:                       # y, n을 누를 때까지 계속 표시한다
            state = f"위험 감지!  구조 신호 {len(unchecked)}건 확인 필요  ({unchecked[-1]['event']['time'][-8:]})"
            view = np.vstack((banner.draw(state, w, (0, 0, 200)), view))
        else:
            view = np.vstack((banner.draw("감지탑  감시 중", w, (70, 90, 30)), view))
        if not opened:
            opened = True
            open_window(SCENE_WINDOW, scene, SCENE_SIZE, 10)
            open_window(TOWER_WINDOW, view, TOWER_SIZE, SCENE_SIZE[0] + 30)
        cv2.imshow(SCENE_WINDOW, scene)
        cv2.imshow(TOWER_WINDOW, view)

    recorder.close()
    player.close()
    hand_detector.close()
    cap.release()
    cv2.destroyAllWindows()
    if voice:
        voice.stop()
    if gemma:
        print("Gemma를 마무리하는 중입니다...")
        gemma.close()


if __name__ == "__main__":
    main()
