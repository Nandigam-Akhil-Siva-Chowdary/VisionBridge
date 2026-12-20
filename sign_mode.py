# sign_mode.py -- Mode 1: sign language -> speech (for people who cannot speak)

import os
import time
from collections import deque, Counter
import cv2
import numpy as np
import joblib
import mediapipe as mp
from features import normalize_landmarks, features_from_pts

MODEL_FILE = "visionbridge_model.pkl"
CONFIDENCE_THRESHOLD = 0.50
BUFFER_LEN = 8
MIN_VOTES = 5
REPEAT_SECONDS = 3.5


class SignMode:
    name = "Sign language mode"

    def __init__(self, speaker, w, h):
        if not os.path.exists(MODEL_FILE):
            raise FileNotFoundError(f"{MODEL_FILE} not found. Run train_model.py first.")
        self.model = joblib.load(MODEL_FILE)
        self.speaker, self.w, self.h = speaker, w, h
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=0,
                                         min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.reset()

    def reset(self):
        self.buffer = deque(maxlen=BUFFER_LEN)
        self.last_spoken, self.last_time = "", 0.0

    def process(self, frame):
        frame = cv2.flip(frame, 1)      # same mirroring as during data collection
        res = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        status = "Waiting for sign..."

        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            self.mp_draw.draw_landmarks(frame, lm, self.mp_hands.HAND_CONNECTIONS)
            is_left = res.multi_handedness[0].classification[0].label == "Left"
            feats = features_from_pts(normalize_landmarks(lm.landmark, self.w, self.h, is_left)).reshape(1, -1)

            probs = self.model.predict_proba(feats)[0]
            idx = int(np.argmax(probs))
            pred, conf = self.model.classes_[idx], float(probs[idx])
            self.buffer.append(pred if conf >= CONFIDENCE_THRESHOLD else "?")
            top, votes = Counter(self.buffer).most_common(1)[0]

            if top not in ("?", "NONE") and votes >= MIN_VOTES:
                status = f"{top} ({conf * 100:.0f}%)"
                now = time.time()
                if top != self.last_spoken or now - self.last_time > REPEAT_SECONDS:
                    if self.speaker.say(top.replace("_", " ")):
                        self.last_spoken, self.last_time = top, now
            elif top == "NONE":
                self.last_spoken = ""
        else:
            self.buffer.clear()
            self.last_spoken = ""
        return frame, status

    def close(self):
        self.hands.close()
