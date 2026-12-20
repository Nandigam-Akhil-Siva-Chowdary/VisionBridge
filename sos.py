# sos.py -- emergency SOS for VisionBridge
#
# When triggered:  saves a snapshot, records video to recordings/, starts a private live camera page,
# reads the GPS position and sends the location + live link + heart rate to the saved contacts
# (SMS through Twilio, and optionally Telegram). Location is re-sent every few minutes.

import os
import re
import base64
import json
import time
import shutil
import socket
import secrets
import threading
import subprocess
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

import sos_config as C

try:
    import serial
except ImportError:
    serial = None


# ======================================================================
#  message senders
# ======================================================================
def send_telegram(token, chat_id, text):
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode()
    with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data, timeout=25) as r:
        return r.status == 200, r.read().decode("utf-8", "ignore")[:200]


def send_sms_twilio(to, text):
    url = f"https://api.twilio.com/2010-04-01/Accounts/{C.TWILIO_SID}/Messages.json"
    data = urllib.parse.urlencode({"To": to, "From": C.TWILIO_FROM, "Body": text[:1500]}).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    cred = base64.b64encode(f"{C.TWILIO_SID}:{C.TWILIO_TOKEN}".encode()).decode()
    req.add_header("Authorization", "Basic " + cred)
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status in (200, 201), "accepted by Twilio"
    except urllib.error.HTTPError as e:
        # Twilio explains the problem in the response body (e.g. unverified number, region not enabled)
        try:
            err = json.loads(e.read().decode("utf-8", "ignore"))
            return False, f"Twilio error {err.get('code')}: {err.get('message')}"
        except Exception:
            return False, f"HTTP {e.code}"


def send_all(text):
    """Send to every configured channel. Returns True if at least one message went out."""
    ok_any = False
    if not (C.TWILIO_SID and C.TWILIO_TOKEN and C.TWILIO_FROM):
        print("[SOS] Twilio is not configured: fill TWILIO_SID, TWILIO_TOKEN and TWILIO_FROM in sos_config.py")
    else:
        for to in C.SMS_TO:
            try:
                ok, info = send_sms_twilio(to, text)
                print(f"[SOS] SMS -> {to}: {'sent' if ok else 'FAILED'} - {info}")
                ok_any |= ok
            except Exception as e:
                print(f"[SOS] SMS -> {to} error: {e}")
    if C.TELEGRAM_BOT_TOKEN:
        for chat in C.TELEGRAM_CHAT_IDS:
            try:
                ok, _ = send_telegram(C.TELEGRAM_BOT_TOKEN, chat, text)
                print(f"[SOS] Telegram -> {chat}: {'sent' if ok else 'FAILED'}")
                ok_any |= ok
            except Exception as e:
                print(f"[SOS] Telegram -> {chat} error: {e}")
    return ok_any


# ======================================================================
#  GPS (NMEA from the NEO-6M)
# ======================================================================
class GPS:
    def __init__(self, port, baud):
        self.port, self.baud = port, baud
        self.lat = self.lon = None
        self.fix = False
        self.sats = 0
        self.updated = 0.0
        self.error = ""
        self._stop = False
        if serial is None:
            self.error = "pyserial not installed"
            return
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _deg(value, hemi):
        if not value or "." not in value:
            return None
        dot = value.index(".")
        deg, minutes = float(value[:dot - 2] or 0), float(value[dot - 2:])
        r = deg + minutes / 60.0
        return -r if hemi in ("S", "W") else r

    def _loop(self):
        while not self._stop:
            try:
                with serial.Serial(self.port, self.baud, timeout=1) as s:
                    self.error = ""
                    while not self._stop:
                        line = s.readline().decode("ascii", "ignore").strip()
                        try:
                            self._parse(line)
                        except (ValueError, IndexError):
                            pass
            except Exception as e:
                self.error = str(e)
                time.sleep(3)

    def _parse(self, line):
        if not line.startswith("$"):
            return
        f = line.split("*")[0].split(",")
        kind = f[0][3:]
        if kind == "RMC" and len(f) > 6:
            if f[2] == "A":
                lat, lon = self._deg(f[3], f[4]), self._deg(f[5], f[6])
                if lat is not None and lon is not None:
                    self.lat, self.lon, self.fix, self.updated = lat, lon, True, time.time()
            else:
                self.fix = False
        elif kind == "GGA" and len(f) > 7:
            self.sats = int(f[7] or 0)
            if f[6] not in ("", "0"):
                lat, lon = self._deg(f[2], f[3]), self._deg(f[4], f[5])
                if lat is not None and lon is not None:
                    self.lat, self.lon, self.fix, self.updated = lat, lon, True, time.time()

    def has_fix(self):
        return self.fix and self.lat is not None and time.time() - self.updated < 10

    def position(self):
        """Current fix, else the last known one, else None."""
        return (self.lat, self.lon) if self.lat is not None else None

    def status(self):
        if self.error:
            return "GPS error"
        return f"GPS fix ({self.sats} sat)" if self.has_fix() else "GPS no fix"


# ======================================================================
#  live camera page
# ======================================================================
PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VisionBridge SOS</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center}
h2{background:#b00020;margin:0;padding:12px}img{width:100%;max-width:720px;background:#000}
a{color:#4fc3f7;font-size:1.2em}p{margin:10px}</style></head><body>
<h2>&#128680; SOS &mdash; live camera</h2>
<img src="/__T__/stream.mjpg" alt="live camera">
<p id="loc">Waiting for location...</p>
<p id="hr"></p>
<script>
async function u(){try{const r=await fetch('/__T__/loc.json');const d=await r.json();
document.getElementById('loc').innerHTML=d.lat?('<a href="'+d.maps+'" target="_blank">&#128205; Open location in Maps</a><br>'+(d.fix?'live GPS fix':'last known position')):'No GPS fix yet';
document.getElementById('hr').textContent=d.bpm?('Heart rate: '+d.bpm+' bpm'):'';}catch(e){}}
setInterval(u,5000);u();
</script></body></html>"""


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def make_handler(mgr):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _auth(self):
            parts = self.path.split("?")[0].strip("/").split("/")
            ok = bool(mgr.active and mgr.token and parts[0] == mgr.token)
            return ok, parts[1:]

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            ok, rest = self._auth()
            if not ok:
                self.send_error(404)
                return
            try:
                if rest in ([], [""]):
                    self._send(200, "text/html; charset=utf-8", PAGE.replace("__T__", mgr.token).encode())
                elif rest == ["snapshot.jpg"]:
                    if mgr.jpeg:
                        self._send(200, "image/jpeg", mgr.jpeg)
                    else:
                        self.send_error(503)
                elif rest == ["loc.json"]:
                    self._send(200, "application/json", json.dumps(mgr.location_info()).encode())
                elif rest == ["stream.mjpg"]:
                    self._stream()
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = 0.0
            while mgr.active:
                with mgr.cond:
                    mgr.cond.wait(2.0)
                jpg, t = mgr.jpeg, mgr.jpeg_t
                if jpg is None or t == last:
                    continue
                last = t
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")

    return Handler


# ======================================================================
#  the SOS manager
# ======================================================================
class SOSManager:
    def __init__(self, speaker, lcd=None, get_bpm=None):
        self.speaker, self.lcd = speaker, lcd
        self.get_bpm = get_bpm or (lambda: 0)
        self.gps = GPS(C.GPS_PORT, C.GPS_BAUD)
        self.active = False
        self.token = None
        self.jpeg, self.jpeg_t = None, 0.0
        self.cond = threading.Condition()
        self.writer = None
        self.started = 0.0
        self._last_jpeg = self._last_rec = 0.0
        self.tunnel_url = None
        self.tunnel_error = ""
        self._tproc = None
        self._closing = False
        os.makedirs(C.RECORD_DIR, exist_ok=True)
        self._start_server()
        threading.Thread(target=self._tunnel_loop, daemon=True).start()

    # ---------- server + tunnel ----------
    def _start_server(self):
        try:
            self.server = ThreadingHTTPServer(("0.0.0.0", C.STREAM_PORT), make_handler(self))
            self.server.daemon_threads = True
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
        except OSError as e:
            self.server = None
            print(f"[SOS] cannot start stream server on port {C.STREAM_PORT}: {e}")

    def _tunnel_loop(self):
        if shutil.which(C.CLOUDFLARED) is None:
            self.tunnel_error = "cloudflared not installed (live link will only work on the same Wi-Fi)"
            print("[SOS]", self.tunnel_error)
            return
        while not self._closing:
            try:
                self._tproc = subprocess.Popen(
                    [C.CLOUDFLARED, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{C.STREAM_PORT}"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                for line in self._tproc.stderr:
                    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                    if m:
                        self.tunnel_url = m.group(0)
                        print("[SOS] public tunnel ready:", self.tunnel_url)
                self._tproc.wait()
            except Exception as e:
                self.tunnel_error = str(e)
            self.tunnel_url = None
            time.sleep(5)

    def live_link(self):
        if self.tunnel_url:
            return f"{self.tunnel_url}/{self.token}/"
        return f"http://{local_ip()}:{C.STREAM_PORT}/{self.token}/ (works only on the same Wi-Fi as the device)"

    # ---------- information ----------
    def location_info(self):
        pos = self.gps.position()
        d = {"fix": self.gps.has_fix(), "sats": self.gps.sats, "bpm": self.get_bpm() or 0,
             "lat": None, "lon": None, "maps": ""}
        if pos:
            d.update(lat=pos[0], lon=pos[1], maps=f"https://maps.google.com/?q={pos[0]:.6f},{pos[1]:.6f}")
        return d

    def _message(self, title):
        lines = [title]
        pos = self.gps.position()
        if pos:
            tag = "live GPS fix" if self.gps.has_fix() else f"last known, {int((time.time() - self.gps.updated) / 60)} min old"
            lines.append(f"Location ({tag}): https://maps.google.com/?q={pos[0]:.6f},{pos[1]:.6f}")
        else:
            lines.append("Location: no GPS fix yet - will send it as soon as I get one")
        lines.append(f"Live camera: {self.live_link()}")
        bpm = self.get_bpm()
        if bpm:
            lines.append(f"Heart rate: {bpm} bpm")
        lines.append("Time: " + time.strftime("%d %b %Y %H:%M:%S"))
        return "\n".join(lines)

    def status_text(self):
        return self.gps.status()

    # ---------- control (called from the main loop) ----------
    def _open_writer(self, base, frame):
        h, w = frame.shape[:2]
        for ext, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG")):
            wr = cv2.VideoWriter(base + ext, cv2.VideoWriter_fourcc(*fourcc), C.RECORD_FPS, (w, h))
            if wr.isOpened():
                print("[SOS] recording to", base + ext)
                return wr
        print("[SOS] could not open video writer")
        return None

    def trigger(self, frame):
        if self.active:
            return
        self.token = secrets.token_urlsafe(9)
        self.started = time.time()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(C.RECORD_DIR, f"sos_{stamp}")
        cv2.imwrite(base + ".jpg", frame)
        self.writer = self._open_writer(base, frame)
        self.jpeg = None
        self.active = True
        print("[SOS] ACTIVATED")
        if self.lcd:
            self.lcd.set_sos(True)
        threading.Thread(target=self._alert, daemon=True).start()

    def cancel(self, reason="cancelled by user"):
        if not self.active:
            return
        self.active = False
        with self.cond:
            self.cond.notify_all()
        if self.writer:
            self.writer.release()
            self.writer = None
        if self.lcd:
            self.lcd.set_sos(False)
        self.speaker.say("Emergency alert stopped", urgent=True)
        print("[SOS] stopped:", reason)
        threading.Thread(target=send_all, args=(f"SOS ended ({reason}). Video saved on the device.",),
                         daemon=True).start()

    def feed(self, frame):
        """Call with every camera frame. Cheap when no SOS is active."""
        if not self.active:
            return
        now = time.time()
        if now - self._last_jpeg >= 1.0 / C.STREAM_FPS:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ok:
                with self.cond:
                    self.jpeg, self.jpeg_t = buf.tobytes(), now
                    self.cond.notify_all()
            self._last_jpeg = now
        if self.writer is not None and now - self._last_rec >= 1.0 / C.RECORD_FPS:
            self.writer.write(frame)
            self._last_rec = now
        if now - self.started > C.SOS_MAX_SECONDS:
            self.cancel("time limit reached")

    # ---------- alert thread ----------
    def _alert(self):
        self.speaker.say("Emergency alert activated. Sending your location.", urgent=True)
        t0 = time.time()
        while self.active and time.time() - t0 < 12 and not (self.gps.has_fix() and self.tunnel_url):
            time.sleep(0.5)

        sent = False
        for attempt in range(6):
            if not self.active:
                return
            sent = send_all(self._message("SOS EMERGENCY! The VisionBridge user needs help."))
            if sent:
                break
            time.sleep(10)
        self.speaker.say("Alert sent" if sent else "Alert could not be sent. Check internet connection.", urgent=False)

        had_fix, had_link = self.gps.has_fix(), bool(self.tunnel_url)
        last_update = time.time()
        while self.active:
            time.sleep(1)
            now = time.time()
            late_fix = not had_fix and self.gps.has_fix()
            late_link = not had_link and self.tunnel_url
            periodic = C.LOCATION_UPDATE_SECONDS and now - last_update >= C.LOCATION_UPDATE_SECONDS and self.gps.position()
            if late_fix or late_link or periodic:
                send_all(self._message("SOS update"))
                had_fix, had_link, last_update = self.gps.has_fix(), bool(self.tunnel_url), now

    def close(self):
        self._closing = True
        if self.active:
            self.cancel("device switched off")
        if self._tproc and self._tproc.poll() is None:
            self._tproc.terminate()
        if self.server:
            self.server.shutdown()
