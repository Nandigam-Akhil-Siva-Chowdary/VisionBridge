# test_hardware.py -- test each new part on its own BEFORE running visionbridge.py
#   python test_hardware.py touch      (touch both sensors for 20 s)
#   python test_hardware.py gps        (shows GPS status for 60 s)
#   python test_hardware.py esp        (talks to the ESP32: heart rate + OLED SOS banner)
#   python test_hardware.py msg        (sends one test SMS to your numbers)

import sys
import time
import json
import urllib.request
import sos_config as C


def touch():
    from gpiozero import Button
    b1 = Button(C.MODE_TOUCH_PIN, pull_up=False)
    b2 = Button(C.SOS_TOUCH_PIN, pull_up=False)
    b1.when_pressed = lambda: print("Touch 1 (MODE) pressed")
    b2.when_pressed = lambda: print("Touch 2 (SOS)  pressed")
    b1.when_released = lambda: print("Touch 1 released")
    b2.when_released = lambda: print("Touch 2 released")
    print("Touch the sensors now (20 s)...")
    time.sleep(20)


def gps():
    from sos import GPS
    g = GPS(C.GPS_PORT, C.GPS_BAUD)
    print("Waiting for GPS (go near a window or outside; first fix can take 1-5 minutes)...")
    for _ in range(60):
        time.sleep(1)
        print(f"{g.status():18s} lat={g.lat} lon={g.lon} {g.error}")


def esp(host="visionbridge-lcd.local"):
    def get(path):
        with urllib.request.urlopen(f"http://{host}{path}", timeout=4) as r:
            return r.read().decode()
    print("ping  ->", get("/ping"))
    print("pulse ->", get("/pulse"), "(bpm 0 = no finger on the sensor)")
    print("Showing SOS banner on the OLED for 4 s...")
    get("/sos?on=1")
    time.sleep(4)
    get("/sos?on=0")
    print("done")


def msg():
    from sos import send_all
    ok = send_all("VisionBridge test message - SOS alerts are working.")
    print("RESULT:", "sent" if ok else "NOT sent (check api key / internet)")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"touch": touch, "gps": gps, "esp": esp, "msg": msg}.get(what)
    if not fn:
        print(__doc__)
    elif what == "esp" and len(sys.argv) > 2:
        esp(sys.argv[2])
    else:
        fn()
