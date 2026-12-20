# caption_mode.py -- Mode 3: live captions (for deaf / hard-of-hearing users)
# The microphone listens to the person talking; Vosk (offline speech recognition) turns
# the speech into text that is shown in large letters on screen and saved to transcript.txt.
#
# Needs a USB microphone (the Pi 4 and Camera Module 2 have no microphone).

import os
import io
import json
import time
import queue
import threading
import zipfile
import urllib.request
import cv2
import numpy as np

# ---------------- settings you can tune ----------------
MODEL_NAME = "vosk-model-small-en-in-0.4"       # Indian English (36 MB)
# MODEL_NAME = "vosk-model-small-en-us-0.15"    # US English (40 MB) -- alternative
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
TRANSCRIPT_FILE = "transcript.txt"
CLEAR_AFTER_SECONDS = 40      # clear the screen after this much silence
FONT_SCALE = 0.95
LINE_HEIGHT = 40
# --------------------------------------------------------


def ensure_model():
    if os.path.isdir(MODEL_NAME):
        return MODEL_NAME
    print(f"Downloading speech model {MODEL_NAME} (one time, ~40 MB)...")
    data = urllib.request.urlopen(MODEL_URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(".")
    return MODEL_NAME


def list_mics():
    import sounddevice as sd
    print(sd.query_devices())


def wrap_text(text, max_width, font, scale, thick):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if cv2.getTextSize(trial, font, scale, thick)[0][0] <= max_width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


class CaptionMode:
    name = "Caption mode"
    announce = False      # a deaf user doesn't need an audio announcement (and the mic would hear it)

    def __init__(self, speaker, w, h, mic=None, lcd=None):
        from vosk import Model, SetLogLevel
        SetLogLevel(-1)
        self.model = Model(ensure_model())
        self.w, self.h, self.mic = w, h, mic
        self.lcd = lcd              # optional ESP32 16x2 LCD link (lcd_display.LcdLink)
        self.q = queue.Queue()
        self.lock = threading.Lock()
        self.stream = None
        self.running = False
        self.error = ""
        self.rate = 16000
        self.history = []           # finished sentences
        self.partial = ""           # words still being recognised
        self.level = 0.0
        self.last_activity = time.time()

    # ---------- audio ----------
    def _callback(self, indata, frames, t, status):
        self.q.put(bytes(indata))
        a = np.frombuffer(indata, dtype=np.int16).astype(np.float32)
        self.level = min(1.0, float(np.sqrt(np.mean(a * a))) / 6000.0)

    def _open_stream(self):
        import sounddevice as sd
        try:
            return sd.RawInputStream(samplerate=16000, blocksize=4000, dtype="int16", channels=1,
                                     device=self.mic, callback=self._callback), 16000
        except Exception:
            rate = int(sd.query_devices(self.mic, "input")["default_samplerate"])
            return sd.RawInputStream(samplerate=rate, blocksize=int(rate / 4), dtype="int16", channels=1,
                                     device=self.mic, callback=self._callback), rate

    def _worker(self, rate):
        from vosk import KaldiRecognizer
        rec = KaldiRecognizer(self.model, rate)
        while self.running:
            try:
                data = self.q.get(timeout=0.3)
            except queue.Empty:
                continue
            if rec.AcceptWaveform(data):
                text = json.loads(rec.Result()).get("text", "").strip()
                if text:
                    self._add_sentence(text)
                with self.lock:
                    self.partial = ""
            else:
                part = json.loads(rec.PartialResult()).get("partial", "").strip()
                with self.lock:
                    self.partial = part
                if part:
                    self.last_activity = time.time()

    def _add_sentence(self, text):
        text = text[0].upper() + text[1:] + "."
        with self.lock:
            self.history.append(text)
            self.history = self.history[-30:]
        self.last_activity = time.time()
        try:
            with open(TRANSCRIPT_FILE, "a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")
        except OSError:
            pass

    # ---------- mode interface ----------
    def reset(self):
        """Called whenever this mode becomes active: start listening and switch the LCD on."""
        self._stop_audio()
        if self.lcd:
            self.lcd.on()
        self.error = ""
        with self.lock:
            self.history, self.partial = [], ""
        while not self.q.empty():
            self.q.get_nowait()
        try:
            self.stream, self.rate = self._open_stream()
            self.stream.start()
        except Exception as e:
            self.error = f"Microphone error: {e}"
            self.stream = None
            return
        self.running = True
        self.last_activity = time.time()
        threading.Thread(target=self._worker, args=(self.rate,), daemon=True).start()

    def pause(self):
        """Called when leaving this mode: stop listening and switch the LCD off."""
        self._stop_audio()
        if self.lcd:
            self.lcd.off()

    def _stop_audio(self):
        self.running = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def process(self, frame):
        canvas = np.zeros((self.h, self.w, 3), np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        top, bottom = 60, self.h - 28
        max_w = self.w - 30

        if self.error:
            if self.lcd:
                self.lcd.show("Microphone error")
            for i, ln in enumerate(wrap_text(self.error, max_w, font, 0.7, 2)):
                cv2.putText(canvas, ln, (15, top + 30 + i * 30), font, 0.7, (0, 0, 255), 2)
            return canvas, "no microphone"

        if time.time() - self.last_activity > CLEAR_AFTER_SECONDS:
            with self.lock:
                self.history = []

        with self.lock:
            hist, part = list(self.history), self.partial

        if self.lcd:        # last 4 lines of the live caption go to the OLED
            self.lcd.show(" ".join(hist[-3:] + ([part] if part else [])))

        rows = []   # (text, colour)
        for s in hist:
            rows += [(ln, (255, 255, 255)) for ln in wrap_text(s, max_w, font, FONT_SCALE, 2)]
        if part:
            rows += [(ln, (0, 220, 255)) for ln in wrap_text(part, max_w, font, FONT_SCALE, 2)]
        if not rows:
            rows = [("Listening...", (120, 120, 120))]

        fit = (bottom - top) // LINE_HEIGHT
        for i, (ln, col) in enumerate(rows[-fit:]):
            cv2.putText(canvas, ln, (15, top + 30 + i * LINE_HEIGHT), font, FONT_SCALE, col, 2)

        # microphone level bar (shows the mic is picking up sound)
        cv2.rectangle(canvas, (15, self.h - 18), (15 + int(200 * self.level), self.h - 8), (0, 200, 0), -1)
        cv2.rectangle(canvas, (15, self.h - 18), (215, self.h - 8), (90, 90, 90), 1)
        cv2.putText(canvas, "mic", (225, self.h - 8), font, 0.45, (150, 150, 150), 1)
        if self.lcd:
            ok = self.lcd.connected
            cv2.putText(canvas, "OLED: connected" if ok else "OLED: not connected", (self.w - 200, self.h - 8),
                        font, 0.5, (0, 200, 0) if ok else (0, 120, 255), 1)
        return canvas, "listening" if self.running else "stopped"

    def close(self):
        self.pause()
