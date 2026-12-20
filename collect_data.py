# collect_data.py
# Records normalized hand landmarks (not skin masks) for each sign.
# Every recording round gets its own session id so train_model.py can validate honestly.

import os
import csv
import time
import cv2
import mediapipe as mp
from picamera2 import Picamera2
from features import normalize_landmarks

DATASET_FILE = "signs_dataset.csv"
SAMPLES_PER_ROUND = 100     # samples saved per press of 'S'
FRAME_SKIP = 2              # save every Nth frame -> less near-duplicate data
W, H = 640, 480

picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"format": "RGB888", "size": (W, H)})
picam2.configure(config)
picam2.start()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=0,
                       min_detection_confidence=0.6, min_tracking_confidence=0.5)

if not os.path.exists(DATASET_FILE):
    with open(DATASET_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["label", "session"] + [f"p{i}" for i in range(63)])


def get_pts(frame_bgr):
    """Returns (normalized_pts or None, raw mediapipe result)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if not res.multi_hand_landmarks:
        return None, None
    lm = res.multi_hand_landmarks[0]
    is_left = res.multi_handedness[0].classification[0].label == "Left"
    return normalize_landmarks(lm.landmark, W, H, is_left), lm


try:
    while True:
        label = input("\nSign label to record ('NONE' = no sign / random hand poses, 'exit' to quit): ").strip().upper()
        if label == "EXIT":
            break
        if not label:
            continue

        total = 0
        print(f"'{label}': press S = record a round of {SAMPLES_PER_ROUND}, N = next label.")
        print("TIP: between rounds change distance, angle, lighting, background, hand (L/R), person.")

        recording, count, session, frame_i = False, 0, 0, 0
        while True:
            frame = cv2.flip(picam2.capture_array(), 1)
            pts, lm = get_pts(frame)
            if lm is not None:
                mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            if recording:
                frame_i += 1
                if pts is not None and frame_i % FRAME_SKIP == 0:
                    with open(DATASET_FILE, "a", newline="") as f:
                        csv.writer(f).writerow([label, session] + pts.ravel().tolist())
                    count += 1
                    total += 1
                if count >= SAMPLES_PER_ROUND:
                    recording = False
                    print(f"Round saved ({total} total for '{label}'). Change pose/position, press S again.")
                status = f"REC {label}: {count}/{SAMPLES_PER_ROUND}"
            else:
                status = f"{label}: total {total} | hand {'OK' if pts is not None else 'NOT FOUND'} | S=record N=next"

            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow("VISIONBRIDGE - Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s") and not recording:
                recording, count, frame_i = True, 0, 0
                session = int(time.time())
            elif key in (ord("n"), ord("q")):
                break

        print(f"Done with '{label}': {total} samples.")
finally:
    hands.close()
    picam2.stop()
    cv2.destroyAllWindows()
