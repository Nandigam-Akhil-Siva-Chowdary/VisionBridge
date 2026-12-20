# visionbridge.py -- VisionBridge v4: one program, three modes + SOS + heart-rate watch
#   1. Sign language mode : hand signs -> spoken words        (for people who cannot speak)
#   2. Blind assist mode  : object detection, scene description + "Stop!"  (for blind / low-vision users)
#   3. Caption mode       : speech -> live on-screen text     (for deaf / hard-of-hearing users)
#
# Touch sensor 1 (GPIO17) = next mode.
# Touch sensor 2 (GPIO27) = SOS (hold ~1 s): snapshot + video recording + GPS location + live camera link
#                           sent to the saved contacts. Hold 5 s while SOS is active to cancel it.
# The ESP32 + OLED on the wrist shows the heart rate all the time, and captions in caption mode.
#
# Run:   python visionbridge.py                    (starts in sign mode)
#        python visionbridge.py --mode caption     (start in another mode)
#        python visionbridge.py --list-mics        (show microphones and their numbers)
#        python visionbridge.py --mode caption --mic 1
#        python visionbridge.py --lcd 192.168.137.50   (ESP32 by IP instead of visionbridge-lcd.local)
#        python visionbridge.py --no-lcd           (run without the ESP32 OLED)
#        python visionbridge.py --no-sos           (run without GPS / SOS)
#        python visionbridge.py --no-display       (no screen; blind use, touch sensors only)
# Keys (camera window): M = next mode, X = test SOS, C = cancel SOS, Q = quit

import argparse
import threading
import time
import cv2
from picamera2 import Picamera2
from speech import Speaker
import sos_config as C

W, H = 640, 480
ORDER = ["sign", "blind", "caption"]
WINDOW = "VisionBridge v4  (M = mode, X = test SOS, C = cancel, Q = quit)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=ORDER, default="sign")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--mic", type=int, default=None, help="microphone device number (see --list-mics)")
    ap.add_argument("--list-mics", action="store_true")
    ap.add_argument("--lcd", default="visionbridge-lcd.local",
                    help="ESP32 OLED hostname or IP address (shown on the OLED at boot)")
    ap.add_argument("--no-lcd", action="store_true", help="do not use the ESP32 OLED")
    ap.add_argument("--no-sos", action="store_true", help="disable GPS / SOS")
    args = ap.parse_args()

    if args.list_mics:
        from caption_mode import list_mics
        list_mics()
        return

    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (W, H)}))
    picam2.start()

    speaker = Speaker()
    lcd = None
    if not args.no_lcd:
        from lcd_display import LcdLink
        lcd = LcdLink(args.lcd)

    sos = None
    if not args.no_sos:
        from sos import SOSManager
        sos = SOSManager(speaker, lcd, get_bpm=lambda: lcd.bpm if lcd else 0)

    modes = {}

    def get_mode(key):
        if key not in modes:            # each mode is loaded only when first used
            if key == "sign":
                from sign_mode import SignMode
                modes[key] = SignMode(speaker, W, H)
            elif key == "blind":
                from blind_mode import BlindMode
                modes[key] = BlindMode(speaker, W, H)
            else:
                from caption_mode import CaptionMode
                modes[key] = CaptionMode(speaker, W, H, mic=args.mic, lcd=lcd)
        return modes[key]

    def enter(key):
        m = get_mode(key)
        m.reset()
        if lcd:
            lcd.set_mode(m.name)
        if getattr(m, "announce", True):
            speaker.say(m.name + " on", urgent=True)
        return m

    # ---------- touch sensors (TTP223: HIGH when touched) ----------
    toggle = threading.Event()
    mode_touch = sos_touch = None
    try:
        from gpiozero import Button
        mode_touch = Button(C.MODE_TOUCH_PIN, pull_up=False, bounce_time=0.05)
        mode_touch.when_pressed = toggle.set
        sos_touch = Button(C.SOS_TOUCH_PIN, pull_up=False, bounce_time=0.05)
    except Exception as e:
        print("Touch sensors not available (keyboard M/X/C still work):", e)

    sos_press_t, sos_fired = None, False

    current = args.mode
    mode = enter(current)

    if not args.no_display:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)   # resizable: drag to enlarge captions

    try:
        while True:
            frame = picam2.capture_array()
            if sos:
                sos.feed(frame)             # live stream + recording while SOS is active (raw camera view)

            key = cv2.waitKey(1) & 0xFF if not args.no_display else 255
            if key == ord("q"):
                break
            if key == ord("m"):
                toggle.set()
            if sos and key == ord("x"):
                sos.trigger(frame)
            if sos and key == ord("c"):
                sos.cancel()

            # --- SOS touch sensor: hold to fire, long hold to cancel ---
            if sos and sos_touch is not None:
                if sos_touch.is_pressed:
                    now = time.time()
                    if sos_press_t is None:
                        sos_press_t = now
                    held = now - sos_press_t
                    if not sos_fired:
                        if not sos.active and held >= C.SOS_HOLD_SECONDS:
                            sos.trigger(frame)
                            sos_fired = True
                        elif sos.active and held >= C.SOS_CANCEL_HOLD_SECONDS:
                            sos.cancel()
                            sos_fired = True
                else:
                    sos_press_t, sos_fired = None, False

            # --- mode touch sensor ---
            if toggle.is_set():
                toggle.clear()
                if hasattr(mode, "pause"):
                    mode.pause()
                current = ORDER[(ORDER.index(current) + 1) % len(ORDER)]
                mode = enter(current)

            frame, status = mode.process(frame)

            if not args.no_display:
                cv2.rectangle(frame, (0, 0), (W, 50), (20, 20, 20), -1)
                cv2.putText(frame, f"{mode.name}: {status}", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)
                info = []
                if sos:
                    info.append(sos.status_text())
                if lcd:
                    info.append(f"HR {lcd.bpm} bpm" if lcd.bpm else "HR --")
                    info.append("watch OK" if lcd.connected else "watch offline")
                cv2.putText(frame, " | ".join(info), (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                if sos and sos.active:
                    cv2.rectangle(frame, (W - 170, 0), (W, 50), (0, 0, 255), -1)
                    cv2.putText(frame, "SOS ACTIVE", (W - 160, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow(WINDOW, frame)
            else:
                time.sleep(0.001)
    finally:
        for m in modes.values():
            m.close()
        if sos:
            sos.close()
        if lcd:
            lcd.close()
        speaker.stop()
        picam2.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
