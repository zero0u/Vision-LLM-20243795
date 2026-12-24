import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# 중간 점 기준으로 각도 계산하는 함수 (수업 코드)
def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    cosine = np.dot(vector1, vector2) / (magnitude1 * magnitude2)
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


# MediaPipe 설정 (수업 코드, 손은 1개만)
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=1)
hand_detector = vision.HandLandmarker.create_from_options(options)
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

# 검지, 중지, 약지, 소지의 각도를 계산할 landmark index (수업 코드에서 엄지만 제외)
finger_angle_points = ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19))
open_angle = 150   # 이 각도 이상이면 편 손가락
fold_angle = 120   # 이 각도 이하면 접은 손가락
time_limit = 3.0   # 손바닥을 편 뒤 이 시간(초) 안에 끝내야 함

# 카메라 (수업 코드)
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

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

step = 0         # 0: 대기, 1: 손바닥 폈음, 2: 엄지 접었음
open_time = 0    # 마지막으로 손바닥을 편 시각
alert_time = 0   # 마지막으로 경고한 시각

while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # 전처리 및 손 탐지 (수업 코드)
    frame = cv2.flip(frame, 0)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    h, w = frame.shape[:2]
    now = time.time()
    pose = "NONE"

    for hand in result.hand_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in hand]

        # 1. 네 손가락 중 편 개수와 접은 개수 세기
        open_count = 0
        fold_count = 0
        for i1, i2, i3 in finger_angle_points:
            angle = calculate_angle(hand[i1], hand[i2], hand[i3])
            if angle >= open_angle:
                open_count += 1
            elif angle <= fold_angle:
                fold_count += 1

        # 2. 엄지 끝(4)이 손바닥 안쪽인지: 새끼 뿌리(17)까지의 거리를 손바닥 너비(5~17)와 비교
        thumb = np.linalg.norm(np.array(points[4]) - np.array(points[17]))
        palm = np.linalg.norm(np.array(points[5]) - np.array(points[17]))
        thumb_in = thumb < palm

        # 3. 손 모양 판별
        if open_count == 4 and not thumb_in:
            pose = "OPEN"
        elif open_count == 4 and thumb_in:
            pose = "TUCK"
        elif fold_count == 4:
            pose = "FIST"

        # landmark 그리기 (수업 코드)
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)
        for point in points:
            cv2.circle(frame, point, 4, (255, 0, 0), -1)

    # 4. 순서 확인: OPEN -> TUCK -> FIST
    if now - open_time > time_limit:
        step = 0

    if pose == "OPEN":
        step = 1
        open_time = now
    elif pose == "TUCK" and step == 1:
        step = 2
    elif pose == "FIST":
        if step == 2:
            alert_time = now
            cv2.imwrite("help.jpg", frame)
            print("구조 신호 감지!")
        step = 0

    # 5. 화면 표시
    cv2.putText(frame, f"{pose}  step {step}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if now - alert_time < 5:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 16)
        cv2.putText(frame, "HELP SIGNAL DETECTED", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Help Signal", frame)

hand_detector.close()
cap.release()
cv2.destroyAllWindows()
