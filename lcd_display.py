# lcd_display.py -- link from the Pi to the ESP32 + 1.3" OLED "watch" over Wi-Fi.
# (File/class names still say "lcd" so the other files keep working; the display is the OLED.)
# Standard library only. All network calls run in a background thread, so a slow or missing
# ESP32 never slows down the camera / caption loop.
#
# ESP32 endpoints:
#   GET  /on  /off            caption text on / off
#   GET  /mode?name=...       current mode name (shown on the watch face)
#   GET  /sos?on=1|0          SOS banner on / off
#   GET  /ping                keep-alive; the reply carries the heart rate  {"ok":1,"bpm":72}
#   POST /text                caption text (up to 3 lines separated by \n)
#   GET  /pulse               heart rate only (works without the Pi link)

import re
import json
import socket
import threading
import urllib.parse
import urllib.request

HEARTBEAT = 5.0       # seconds between keep-alive pings (ESP32 drops back to the plain watch face after 20 s)
RETRY = 2.0           # seconds between reconnect attempts
MIN_GAP = 0.25        # minimum seconds between text updates


def format_lcd(text, cols=18, rows=3):
    """Plain text -> the last `rows` lines of `cols` characters, joined by newlines.
    Works like TV captions: new words push older lines up. ASCII only."""
    text = re.sub(r"\s+", " ", text.encode("ascii", "ignore").decode()).strip()
    if not text:
        return ""
    lines, cur = [], ""
    for word in text.split(" "):
        while len(word) > cols:                      # very long word: split it
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(word[:cols])
            word = word[cols:]
        if not word:
            continue
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= cols:
            cur += " " + word
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return "\n".join(lines[-rows:])


class LcdLink:
    def __init__(self, host="visionbridge-lcd.local", port=80, timeout=2.0, cols=18, rows=3):
        # 1.3" OLED (128x64): 18 characters x 3 caption lines + a heart-rate footer
        self.host, self.port, self.timeout = host, port, timeout
        self.cols, self.rows = cols, rows
        self.connected = False
        self.last_error = ""
        self.bpm = 0                         # latest heart rate reported by the ESP32
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopev = threading.Event()
        self._want = {"mode": "", "captions": False, "text": "", "sos": False}
        self._sent = {}                      # what the ESP32 is known to have
        self._ip = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ---------- public API (cheap, never blocks) ----------
    def set_mode(self, name):
        with self._lock:
            self._want["mode"] = name
        self._wake.set()

    def set_sos(self, flag):
        with self._lock:
            self._want["sos"] = bool(flag)
        self._wake.set()

    def on(self):
        with self._lock:
            self._want["captions"], self._want["text"] = True, ""
            self._sent.pop("text", None)
        self._wake.set()

    def off(self):
        with self._lock:
            self._want["captions"], self._want["text"] = False, ""
        self._wake.set()

    def show(self, raw_text):
        t = format_lcd(raw_text, self.cols, self.rows) or "Listening..."
        with self._lock:
            if not self._want["captions"] or t == self._want["text"]:
                return
            self._want["text"] = t
        self._wake.set()

    def close(self):
        self.off()
        self.set_sos(False)
        import time
        t0 = time.time()
        while time.time() - t0 < 3 and (self._sent.get("captions") is not False or self._sent.get("sos") is not False):
            if not self.connected:
                break
            time.sleep(0.05)
        self._stopev.set()
        self._wake.set()
        self._thread.join(timeout=4)

    # ---------- background thread ----------
    def _request(self, path, body=None):
        try:
            if self._ip is None:
                self._ip = socket.gethostbyname(self.host)
            req = urllib.request.Request(
                f"http://{self._ip}:{self.port}{path}",
                data=None if body is None else body.encode("ascii", "ignore"),
                method="GET" if body is None else "POST",
                headers={"Content-Type": "text/plain"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = r.read().decode("ascii", "ignore")
            try:
                self.bpm = int(json.loads(data).get("bpm", 0))
            except (ValueError, AttributeError):
                pass
            self.connected = True
            return True
        except Exception as e:
            self.connected, self._ip, self.last_error = False, None, str(e)
            return False

    def _next_job(self, want):
        s = self._sent
        if want["mode"] and s.get("mode") != want["mode"]:
            return "mode", "/mode?name=" + urllib.parse.quote(want["mode"]), None
        if s.get("sos") != want["sos"]:
            return "sos", f"/sos?on={int(want['sos'])}", None
        if s.get("captions") != want["captions"]:
            return "captions", "/on" if want["captions"] else "/off", None
        if want["captions"] and want["text"] and s.get("text") != want["text"]:
            return "text", "/text", want["text"]
        return None

    def _loop(self):
        while not self._stopev.is_set():
            with self._lock:
                want = dict(self._want)
            job = self._next_job(want)
            if job:
                key, path, body = job
                if self._request(path, body):
                    self._sent[key] = want[key]
                    if key == "text":
                        self._stopev.wait(MIN_GAP)
                else:
                    self._sent.clear()                  # ESP32 lost -> resend everything when it is back
                    self._stopev.wait(RETRY)
                continue
            if not self._request("/ping"):
                self._sent.clear()
                self._stopev.wait(RETRY)
                continue
            self._wake.wait(HEARTBEAT)
            self._wake.clear()
