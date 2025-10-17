# infer_webcam.py
from __future__ import annotations
import os, warnings
from collections import deque, Counter
import cv2
import numpy as np
from joblib import load

# ลด log จุกจิก
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype()", category=UserWarning)

# — รองรับ import MediaPipe Hands หลายแบบ —
try:
    from mediapipe.solutions.hands import Hands as MPHands
    from mediapipe.solutions.drawing_utils import draw_landmarks
    from mediapipe.solutions.hands import HAND_CONNECTIONS
except Exception:
    try:
        from mediapipe.python.solutions.hands import Hands as MPHands
        from mediapipe.python.solutions.drawing_utils import draw_landmarks
        from mediapipe.python.solutions.hands import HAND_CONNECTIONS
    except Exception:
        import mediapipe as mp
        MPHands = mp.solutions.hands.Hands  # type: ignore
        draw_landmarks = mp.solutions.drawing_utils.draw_landmarks  # type: ignore
        HAND_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS  # type: ignore

import features  # ฟีเจอร์จาก landmarks

def main():
    model = load('asl_svc.joblib')
    hist = deque(maxlen=7)  # ทำให้ผลนิ่งขึ้น (mode ของ 7 เฟรมล่าสุด)

    # กล้อง: ลองแบบปกติก่อน ถ้าไม่ติด ใช้ DirectShow (Windows)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera (index 0)")

    with MPHands(static_image_mode=False, max_num_hands=1,
                 min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # ให้เป็นมุมเซลฟีอ่านง่าย
            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            pred_label = ''
            if res.multi_hand_landmarks:
                hand = res.multi_hand_landmarks[0]
                pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32)
                feat = features.extract_features(pts).reshape(1, -1)
                label = model.predict(feat)[0]
                hist.append(label)
                pred_label = Counter(hist).most_common(1)[0][0]
                draw_landmarks(frame, hand, HAND_CONNECTIONS)

            cv2.putText(frame, f'Pred: {pred_label}', (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow('ASL XYZ Inference', frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):  # ESC หรือ q เพื่อออก
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
