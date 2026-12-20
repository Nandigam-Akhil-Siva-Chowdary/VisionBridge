# blind_mode.py -- Mode 2: scene description + obstacle warnings (for blind / low-vision users)
#
# Objects are found with MediaPipe's EfficientDet-Lite0 detector (80 COCO classes, runs on a Pi 4).
# Distance is ESTIMATED from the size of each box (pinhole camera model + typical real-world height
# of the object class), so it is approximate -- good enough for "close / near / far", not a ruler.

import os
import time
import math
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------- settings you can tune ----------------
MODEL_FILE = "efficientdet_lite0.tflite"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
             "efficientdet_lite0/float32/1/efficientdet_lite0.tflite")
SCORE_THRESHOLD = 0.45
STOP_DIST = 1.5          # metres: obstacle in your path closer than this -> "Stop!"
WARN_DIST = 3.0          # metres: obstacle in your path closer than this -> "ahead" warning
DESCRIBE_EVERY = 7.0     # seconds between automatic scene descriptions
STOP_REPEAT = 2.5        # seconds between repeated stop alerts while still too close
WARN_REPEAT = 5.0        # seconds between repeated warnings for the same object
PATH_LEFT, PATH_RIGHT = 0.30, 0.70   # fraction of frame width that counts as "your path"
H_FOV_DEG = 62.2         # Raspberry Pi Camera Module 2 horizontal field of view
MIN_OBSTACLE_HEIGHT = 0.4  # ignore small things (cups, phones...) for stop alerts
# --------------------------------------------------------

# typical real heights in metres (used for distance estimation)
HEIGHTS = {
    "person": 1.7, "bicycle": 1.0, "car": 1.5, "motorcycle": 1.1, "bus": 3.0, "truck": 3.0,
    "traffic light": 0.8, "fire hydrant": 0.6, "stop sign": 0.75, "bench": 0.45, "bird": 0.2,
    "cat": 0.3, "dog": 0.5, "horse": 1.6, "cow": 1.4, "backpack": 0.5, "umbrella": 0.9,
    "suitcase": 0.6, "chair": 0.9, "couch": 0.9, "potted plant": 0.5, "bed": 0.6,
    "dining table": 0.75, "toilet": 0.4, "tv": 0.5, "laptop": 0.25, "refrigerator": 1.7,
    "oven": 0.9, "sink": 0.3, "bottle": 0.25, "cup": 0.1, "cell phone": 0.15, "book": 0.2,
    "clock": 0.3, "vase": 0.3,
}
DEFAULT_HEIGHT = 0.5


def ensure_model():
    if not os.path.exists(MODEL_FILE):
        print("Downloading object detection model (one time, ~4 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)


def plural(name, n):
    if n == 1:
        return f"a {name}" if name[0] not in "aeiou" else f"an {name}"
    if name == "person":
        return f"{n} people"
    return f"{n} {name}s"


def dist_text(d):
    if d < 1.0:
        return "less than 1 meter"
    r = int(round(d))
    return f"{r} meter" if r == 1 else f"{r} meters"


class BlindMode:
    name = "Blind assist mode"

    def __init__(self, speaker, w, h):
        ensure_model()
        self.speaker, self.w, self.h = speaker, w, h
        self.focal_px = (w / 2.0) / math.tan(math.radians(H_FOV_DEG / 2.0))
        opts = vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_FILE),
            score_threshold=SCORE_THRESHOLD, max_results=10,
            running_mode=vision.RunningMode.IMAGE)
        self.detector = vision.ObjectDetector.create_from_options(opts)
        self.reset()

    def reset(self):
        self.danger_frames = 0
        self.clear_frames = 0
        self.stopped = False
        self.last_stop = 0.0
        self.last_describe = 0.0
        self.last_warn = {}

    # ---------- perception ----------
    def estimate_distance(self, name, y, bh):
        dist = HEIGHTS.get(name, DEFAULT_HEIGHT) * self.focal_px / max(bh, 1)
        top, bottom = y <= 3, y + bh >= self.h - 3
        if top and bottom:        # fills the whole frame height -> very close
            dist *= 0.4
        elif top or bottom:       # cut off by a frame edge -> closer than it looks
            dist *= 0.6
        return dist

    def detect(self, frame):
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        objs = []
        for d in res.detections:
            cat = d.categories[0]
            bb = d.bounding_box
            x, y, bw, bh = bb.origin_x, bb.origin_y, bb.width, bb.height
            cx = (x + bw / 2.0) / self.w
            where = "on your left" if cx < 0.35 else "on your right" if cx > 0.65 else "ahead"
            in_path = x < PATH_RIGHT * self.w and (x + bw) > PATH_LEFT * self.w
            objs.append({
                "name": cat.category_name, "score": cat.score, "box": (x, y, bw, bh),
                "dist": self.estimate_distance(cat.category_name, y, bh),
                "where": where, "in_path": in_path,
                "obstacle": HEIGHTS.get(cat.category_name, DEFAULT_HEIGHT) >= MIN_OBSTACLE_HEIGHT,
            })
        objs.sort(key=lambda o: o["dist"])
        return objs

    # ---------- speech logic ----------
    def describe(self, objs):
        groups = {}
        for o in objs:
            k = (o["name"], o["where"])
            n, dmin = groups.get(k, (0, 99.0))
            groups[k] = (n + 1, min(dmin, o["dist"]))
        items = sorted(groups.items(), key=lambda kv: kv[1][1])[:4]
        parts = [f"{plural(name, n)} {where}, {dist_text(d)}" for (name, where), (n, d) in items]
        return "I see " + ". ".join(parts)

    def process(self, frame):
        now = time.time()
        objs = self.detect(frame)
        danger = [o for o in objs if o["obstacle"] and o["in_path"] and o["dist"] <= STOP_DIST]
        near = [o for o in objs if o["obstacle"] and o["in_path"] and STOP_DIST < o["dist"] <= WARN_DIST]
        status = f"{len(objs)} objects"

        # 1) danger: highest priority
        if danger:
            self.danger_frames += 1
            self.clear_frames = 0
        else:
            self.danger_frames = max(0, self.danger_frames - 1)
            self.clear_frames += 1

        if danger and self.danger_frames >= 2:
            o = danger[0]
            status = f"STOP! {o['name']} {o['dist']:.1f}m"
            if now - self.last_stop > (STOP_REPEAT if self.stopped else 0):
                msg = f"Stop! {o['name']} very close ahead"
                if self.speaker.say(msg, urgent=not self.stopped):
                    self.last_stop = now
                    self.stopped = True
        elif self.stopped and self.clear_frames >= 5:
            self.stopped = False
            self.speaker.say("Path clear", urgent=True)

        # 2) caution + 3) periodic scene description (only when not in danger)
        if not danger and not self.stopped:
            for o in near:
                if now - self.last_warn.get(o["name"], 0) > WARN_REPEAT:
                    if self.speaker.say(f"{o['name']} ahead, {dist_text(o['dist'])}"):
                        self.last_warn[o["name"]] = now
                    break
            if objs and now - self.last_describe > DESCRIBE_EVERY and not self.speaker.busy():
                if self.speaker.say(self.describe(objs)):
                    self.last_describe = now

        # overlay
        for o in objs:
            x, y, bw, bh = o["box"]
            hot = o in danger
            color = (0, 0, 255) if hot else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            cv2.putText(frame, f"{o['name']} {o['dist']:.1f}m", (x, max(15, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.line(frame, (int(PATH_LEFT * self.w), 55), (int(PATH_LEFT * self.w), self.h), (255, 200, 0), 1)
        cv2.line(frame, (int(PATH_RIGHT * self.w), 55), (int(PATH_RIGHT * self.w), self.h), (255, 200, 0), 1)
        return frame, status

    def close(self):
        self.detector.close()