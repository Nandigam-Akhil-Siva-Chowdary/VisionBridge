# VisionBridge

**One wearable assistive device for three disabilities, with a built-in emergency SOS and a heart-rate wrist display.**

VisionBridge runs on a Raspberry Pi 4 with a camera and gives each user the help they need in a single device:

| User | Mode | What the device does |
|---|---|---|
| Cannot speak | **Sign language mode** | Recognises hand signs from the camera and speaks them aloud |
| Blind / low vision | **Blind assist mode** | Detects objects, describes the scene, estimates distance, and shouts "Stop!" for close obstacles |
| Cannot hear | **Caption mode** | Turns speech into live captions on screen and on a wrist OLED |

Two touch sensors control it: one switches mode, the other sends an **SOS** (live camera link, GPS location and heart rate sent by SMS). A wrist unit (ESP32 + OLED + pulse sensor) works like a small smartwatch: it shows heart rate all the time and live captions in caption mode.

> **Status:** academic / prototype project. It has not been clinically validated and must not be relied on as a safety or medical device. See [Limitations](#limitations).

---

## Table of contents
1. [Features](#features)
2. [System architecture](#system-architecture)
3. [Hardware](#hardware)
4. [Wiring](#wiring)
5. [How each part works](#how-each-part-works)
6. [Project structure](#project-structure)
7. [Installation](#installation)
8. [Configuration](#configuration)
9. [Running](#running)
10. [Testing](#testing)
11. [Training your own signs](#training-your-own-signs)
12. [Pi to ESP32 protocol](#pi-to-esp32-protocol)
13. [Troubleshooting](#troubleshooting)
14. [Security and privacy](#security-and-privacy)
15. [Limitations](#limitations)
16. [Future work](#future-work)

---

## Features

- **Three assistive modes in one program**, switched by a touch sensor (or the `M` key).
- **Sign language to speech:** MediaPipe hand landmarks + a scikit-learn classifier (85 geometric features), with vote smoothing and a `NONE` class to avoid false words.
- **Blind assist:** EfficientDet-Lite0 object detection (80 COCO classes) on the Pi, approximate distance from box size, left / ahead / right position, periodic spoken scene descriptions, and urgent "Stop!" alerts for obstacles in the walking path.
- **Live captions:** fully offline speech recognition with Vosk (Indian English model by default), shown in large text on screen, mirrored to the wrist OLED, and saved to `transcript.txt`.
- **Emergency SOS:** hold touch sensor 2. The device records video, starts a private live camera page, reads GPS, and texts the contact the location, live link and heart rate. Location is re-sent periodically; a long hold cancels it.
- **Wrist heart-rate monitor:** ESP32 + pulse sensor + 1.3" OLED. It keeps working even when the Pi is off, and the heart rate is included in SOS messages.
- **Resilient:** the Pi and ESP32 reconnect automatically; network calls run in background threads so a slow or missing ESP32 never slows the camera loop.

---

## System architecture

```mermaid
flowchart LR
    subgraph PI["Raspberry Pi 4"]
        CAM["Camera Module 2"] --> MAIN["visionbridge.py<br/>main loop"]
        T1["Touch 1 (GPIO17)<br/>change mode"] --> MAIN
        T2["Touch 2 (GPIO27)<br/>SOS"] --> MAIN
        MIC["USB microphone"] --> CAPTION
        GPS["NEO-6M GPS<br/>(serial)"] --> SOS
        MAIN --> SIGN["sign_mode.py<br/>MediaPipe Hands + classifier"]
        MAIN --> BLIND["blind_mode.py<br/>EfficientDet-Lite0"]
        MAIN --> CAPTION["caption_mode.py<br/>Vosk (offline ASR)"]
        MAIN --> SOS["sos.py<br/>record, stream, alert"]
        SIGN --> SPEECH["speech.py<br/>espeak-ng"]
        BLIND --> SPEECH
        SPEECH --> SPK["Bluetooth speaker"]
        CAPTION --> LINK["lcd_display.py<br/>(OLED link)"]
        MAIN --> LINK
        SOS --> LINK
    end

    LINK <-- "HTTP over Wi-Fi hotspot" --> ESP

    subgraph WRIST["Wrist unit"]
        ESP["ESP32<br/>web server + pulse task"] --> OLED["1.3 inch OLED"]
        PULSE["Pulse sensor"] --> ESP
    end

    SOS -- "SMS (Twilio API)" --> PHONE["Emergency contact"]
    SOS -- "Cloudflare quick tunnel" --> VIEWER["Live camera page<br/>(contact's browser)"]
```

### Data flow in one sentence per mode
- **Sign:** camera frame, then hand landmarks, then normalised 85-feature vector, then classifier, then 5-of-8 vote, then spoken word.
- **Blind:** camera frame, then object detector, then distance and position per object, then Stop / warning / description speech.
- **Caption:** microphone, then Vosk, then text on the Pi screen and (via HTTP) on the wrist OLED.
- **SOS:** touch, then snapshot + recording + private stream, then GPS + heart rate, then SMS to the contact.

---

## Hardware

| Part | Quantity | Purpose |
|---|---|---|
| Raspberry Pi 4 Model B | 1 | Main computer |
| Raspberry Pi Camera Module 2 | 1 | Vision for all camera-based features |
| ESP32 dev board | 1 | Wrist unit: pulse reading, OLED, Wi-Fi server |
| 1.3" OLED, SH1106, 128x64, I2C | 1 | Watch / caption display |
| Pulse sensor (analog) | 1 | Heart-rate monitoring |
| Touch sensor module (TTP223) | 2 | Mode switch and SOS |
| GPS module NEO-6M | 1 | Location for SOS |
| USB microphone | 1 | Captions (the Pi has no microphone) |
| Bluetooth speaker or headphones | 1 | Spoken output |
| Phone with mobile hotspot | 1 | Wi-Fi for the Pi and ESP32 and the internet for SOS |

---

## Wiring

### Raspberry Pi

| Part | Part pin | Pi pin |
|---|---|---|
| Touch sensor 1 (mode) | VCC | 3.3V (pin 1) |
| | GND | GND (pin 6) |
| | SIG | GPIO17 (pin 11) |
| Touch sensor 2 (SOS) | VCC | 3.3V (pin 17) |
| | GND | GND (pin 14) |
| | SIG | GPIO27 (pin 13) |
| NEO-6M GPS | VCC | 5V (pin 2) |
| | GND | GND (pin 9) |
| | TX | GPIO15 / RXD (pin 10) |
| | RX | GPIO14 / TXD (pin 8) |
| Camera Module 2 | ribbon | CSI camera port |

The GPS TX goes to the Pi RX and the GPS RX goes to the Pi TX (crossed).

### ESP32 wrist unit

| Part | Part pin | ESP32 pin |
|---|---|---|
| OLED | GND | GND |
| | VCC | 3V3 |
| | SDA | GPIO21 |
| | SCL | GPIO22 |
| Pulse sensor | black (-) | GND |
| | red (+) | 3V3 |
| | purple (S) | GPIO34 (ADC1, keeps working with Wi-Fi on) |

---

## How each part works

### Sign language mode (`sign_mode.py`, `features.py`)
1. MediaPipe Hands finds 21 landmarks on one hand.
2. `normalize_landmarks` moves the wrist to the origin, scales by palm size (distance-from-camera invariance), and mirrors left hands so one model fits both hands.
3. `features_from_pts` builds an **85-dimension vector**: 60 coordinates, 5 tip-to-wrist distances, 10 tip-to-tip distances, 10 finger-bend cosines.
4. The saved scikit-learn model predicts a sign with a probability. Predictions below `CONFIDENCE_THRESHOLD` (0.50) count as unknown.
5. The last 8 predictions are kept; a word is spoken only when it has at least 5 votes, and is not repeated for 3.5 seconds. The `NONE` class stops random hand poses from speaking.

The same `features.py` is used for data collection, training and live prediction, so the three can never drift apart.

### Blind assist mode (`blind_mode.py`)
- **Detector:** MediaPipe EfficientDet-Lite0 (auto-downloaded, about 4 MB).
- **Distance:** estimated with the pinhole camera model, `distance = real_height x focal_px / box_height_px`, using a typical real-world height per object class. Boxes cut off by the frame edge are treated as closer. This is approximate and good for "close / near / far", not as a ruler.
- **Position:** left, ahead or right from the box centre. "Your path" is the middle 30% to 70% of the frame.
- **Speech rules (highest priority first):**
  1. Obstacle in the path closer than 1.5 m: urgent **"Stop! ... very close ahead"**, repeated every 2.5 s, then "Path clear".
  2. Obstacle between 1.5 m and 3 m: "chair ahead, 2 meters".
  3. Every 7 s when quiet: a short scene description, such as "I see a person ahead, 2 meters".

### Caption mode (`caption_mode.py`)
- Vosk (offline) turns microphone audio into text, with live partial words and finished sentences.
- The Pi screen shows large text; the OLED shows the last 3 lines (18 characters wide).
- Sentences are saved with timestamps to `transcript.txt`; the screen clears after 40 seconds of silence.
- No spoken announcement is made when this mode starts, because a deaf user does not need it and the microphone would hear it.

### Emergency SOS (`sos.py`)
Triggered by holding touch sensor 2 for about 1 second (`X` key for testing).

1. Saves a snapshot and starts recording to `recordings/`.
2. Starts a private live page with a random secret token in the URL. It works only while SOS is active.
3. A free Cloudflare quick tunnel (`cloudflared`) makes the page reachable from anywhere. Without it, the link works only on the same Wi-Fi.
4. Waits up to 12 seconds for a GPS fix and the tunnel, then sends an SMS to every number in `SMS_TO`.
5. If it could not send (no internet), it retries. If there was no GPS fix yet, it sends the location as soon as one appears, and then every 2 minutes while SOS is active.
6. Holding touch 2 for 5 seconds cancels it and sends an "SOS ended" message. It also stops by itself after 15 minutes.

Example message:
```
SOS EMERGENCY! The VisionBridge user needs help.
Location (live GPS fix): https://maps.google.com/?q=16.306652,80.436540
Live camera: https://xxxx.trycloudflare.com/<secret>/
Heart rate: 92 bpm
Time: 20 Dec 2026 12:30:05
```

### Wrist unit (`visionbridge_oled.ino`)
- A dedicated FreeRTOS task samples the pulse sensor every 2 ms on its own core, so Wi-Fi and OLED drawing never make it miss a beat. An adaptive-threshold beat detector averages the last 10 beat intervals; values outside 40 to 190 bpm are rejected, and no beat for 2.5 s means "no finger".
- The ESP32 runs a small web server. The Pi tells it the mode name, SOS state and caption text.
- If the Pi is silent for 20 seconds, the ESP32 falls back to a plain heart-rate watch face.

| OLED screen | When | Shows |
|---|---|---|
| Watch face | Default, or Pi offline | Mode name, big BPM, flashing heart, link status |
| SOS banner | SOS active | Inverted "!! SOS ACTIVE !!" bar on top |
| Captions | Caption mode | 3 caption lines + `HR 72 bpm` footer |

---

## Project structure

```
VisionBridge/
├── visionbridge.py            # main program: modes, touch sensors, SOS, OLED link
├── sign_mode.py               # mode 1: sign language -> speech
├── blind_mode.py              # mode 2: object detection, distance, warnings
├── caption_mode.py            # mode 3: speech -> live captions
├── features.py                # shared landmark normalisation + feature extraction
├── speech.py                  # text-to-speech through espeak-ng
├── lcd_display.py             # Pi -> ESP32/OLED link (HTTP, background thread)
├── sos.py                     # SOS: GPS, recording, live stream, tunnel, SMS
├── sos_config.py              # touch pins, GPS, Twilio, SOS settings
├── collect_data.py            # record sign samples with the camera
├── train_model.py             # train + honestly evaluate the sign classifier
├── test_hardware.py           # per-part hardware tests (touch, gps, esp, msg)
├── signs_dataset.csv          # recorded hand landmarks (your data)
├── visionbridge_model.pkl     # trained sign classifier
├── visionbridge_oled/
│   └── visionbridge_oled.ino  # ESP32 wrist-unit sketch
├── recordings/                # SOS videos and snapshots (created automatically)
└── README.md
```

Models for object detection (`efficientdet_lite0.tflite`) and speech (`vosk-model-small-en-in-0.4/`) are downloaded automatically on first use.

---

## Installation

### 1. Raspberry Pi (Raspberry Pi OS)

```bash
sudo apt update
sudo apt install -y python3-picamera2 espeak-ng libportaudio2

# create a virtual environment that can see the system picamera2
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install mediapipe opencv-python numpy scikit-learn joblib vosk sounddevice pyserial gpiozero
```

Enable the GPS serial port:
```bash
sudo raspi-config
# Interface Options > Serial Port
#   Login shell over serial: No
#   Serial port hardware enabled: Yes
sudo reboot
```

Install `cloudflared` (free tunnel for the live camera link):
```bash
uname -m     # aarch64 -> "arm64", armv7l -> "arm"
sudo wget -O /usr/local/bin/cloudflared \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64
sudo chmod +x /usr/local/bin/cloudflared
```

Pair the Bluetooth speaker with the Pi and make it the default audio output.

### 2. ESP32 wrist unit
1. Install the Arduino IDE and the **ESP32** board package.
2. Install the **U8g2** library (Library Manager).
3. Open `visionbridge_oled/visionbridge_oled.ino` and set your hotspot name and password:
   ```cpp
   const char* WIFI_SSID = "YOUR_HOTSPOT_NAME";
   const char* WIFI_PASS = "YOUR_HOTSPOT_PASSWORD";
   ```
4. Select your ESP32 board and port, then upload. Open the Serial Monitor at **115200 baud** to see the IP address and Wi-Fi status.

### 3. Phone hotspot
- Turn on the mobile hotspot with **2.4 GHz** band and **WPA2** security (the ESP32 does not support 5 GHz).
- Connect both the Pi and the ESP32 to it. The hotspot also provides the internet for SOS.

### 4. Twilio (SMS for SOS)
1. Create an account at twilio.com and get a phone number.
2. Copy the **Account SID** and **Auth Token** from the console.
3. On a trial account, verify the receiving number under **Verified Caller IDs**, and enable **India** under **Messaging > Settings > Geo permissions**.
4. Fill in `sos_config.py` (see [Configuration](#configuration)).

---

## Configuration

All SOS and hardware settings are in `sos_config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `MODE_TOUCH_PIN` | 17 | GPIO (BCM) of the mode touch sensor |
| `SOS_TOUCH_PIN` | 27 | GPIO (BCM) of the SOS touch sensor |
| `SOS_HOLD_SECONDS` | 1.0 | Hold time to fire SOS (0 = instant) |
| `SOS_CANCEL_HOLD_SECONDS` | 5.0 | Hold time to cancel an active SOS |
| `GPS_PORT` / `GPS_BAUD` | `/dev/serial0` / 9600 | GPS serial settings |
| `TWILIO_SID`, `TWILIO_TOKEN`, `TWILIO_FROM` | empty | Twilio credentials and sender number |
| `SMS_TO` | list | Numbers that receive SOS SMS (with country code) |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_IDS` | empty | Optional extra channel |
| `STREAM_PORT`, `STREAM_FPS` | 8080, 10 | Live camera server settings |
| `RECORD_DIR`, `RECORD_FPS` | `recordings`, 15 | Where and how SOS video is saved |
| `SOS_MAX_SECONDS` | 900 | SOS stops itself after this long |
| `LOCATION_UPDATE_SECONDS` | 120 | How often the location is re-sent (0 = off) |

Mode behaviour can be tuned at the top of each mode file, for example `STOP_DIST` and `WARN_DIST` in `blind_mode.py`, `CONFIDENCE_THRESHOLD` in `sign_mode.py`, and `MODEL_NAME` in `caption_mode.py`.

---

## Running

```bash
source venv/bin/activate
python visionbridge.py                      # starts in sign mode
python visionbridge.py --mode caption       # start in another mode
python visionbridge.py --list-mics          # find the microphone number
python visionbridge.py --mode caption --mic 1
python visionbridge.py --lcd 192.168.43.50  # ESP32 by IP instead of visionbridge-lcd.local
python visionbridge.py --no-lcd             # without the wrist unit
python visionbridge.py --no-sos             # without GPS / SOS
python visionbridge.py --no-display         # headless (touch sensors only)
```

**Controls**

| Input | Action |
|---|---|
| Touch sensor 1 / key `M` | Next mode (sign, blind, caption) |
| Hold touch sensor 2 about 1 s / key `X` | Start SOS |
| Hold touch sensor 2 for 5 s / key `C` | Cancel SOS |
| Key `Q` | Quit |

---

## Testing

Test each part on its own before running the full program:

```bash
python test_hardware.py touch   # touch both sensors; prints "pressed"
python test_hardware.py gps     # GPS status for 60 s (needs a clear sky)
python test_hardware.py esp     # ESP32 ping, heart rate, SOS banner on the OLED
python test_hardware.py msg     # sends one test SMS to SMS_TO
```

Full-system checklist:

- [ ] Each of the three modes works (sign word spoken, "Stop!" near an obstacle, captions on screen and OLED).
- [ ] Heart rate appears on the OLED within about 10 s and matches a reference within a few bpm.
- [ ] SOS: SMS arrives with location, live link and heart rate.
- [ ] The live link opens on another phone using mobile data.
- [ ] A video and snapshot appear in `recordings/`.
- [ ] A 5-second hold cancels SOS and an "ended" SMS arrives.
- [ ] Power-cycling the ESP32 or Pi reconnects automatically.

---

## Training your own signs

The dataset and model files are included, but you can record new signs:

```bash
python collect_data.py     # type a label, press S to record a round, N for next label
python train_model.py      # evaluates SVM / RandomForest / ExtraTrees, saves the best one
```

Tips for a model that works outside the lab:
- Record each sign in **several separate rounds** (press `S` more than once) and change distance, angle, lighting, background, hand and person between rounds.
- Record a `NONE` label with random hand poses so idle hands don't trigger words.
- `train_model.py` validates by recording **session**, not by frame, so near-identical consecutive frames never appear in both train and test. The reported accuracy is therefore honest. Augmentation is applied to training data only.
- The dataset file must be named `signs_dataset.csv`, as used by `collect_data.py` and `train_model.py`.

---

## Pi to ESP32 protocol

The ESP32 serves plain HTTP on port 80 (`visionbridge-lcd.local` or its IP). Every reply is JSON: `{"ok":1,"bpm":72}`.

| Endpoint | Method | Purpose |
|---|---|---|
| `/ping` | GET | Keep-alive (the Pi sends it every 5 s) and returns the heart rate |
| `/pulse` | GET | Heart rate only |
| `/mode?name=Caption%20mode` | GET | Mode name for the watch face |
| `/sos?on=1` or `0` | GET | Show or hide the SOS banner |
| `/on`, `/off` | GET | Caption display on / off |
| `/text` | POST | Caption text, up to 3 lines separated by `\n` |

If the ESP32 is unreachable, the Pi resends its full state once it comes back.

---

## Troubleshooting

| Problem | What to check |
|---|---|
| ESP32 shows "Hotspot not seen" | Hotspot is off, on 5 GHz, or the name is wrong. Set the band to 2.4 GHz |
| ESP32 sees the hotspot but cannot join | Wrong password, or the hotspot uses WPA3. Use WPA2-Personal |
| `watch offline` in the camera window | ESP32 and Pi must be on the same hotspot. Try `--lcd <ESP32 IP>` |
| No GPS fix | Go outside or near a window. The first fix can take a few minutes |
| `[SOS] SMS ... FAILED` | Read the Twilio error: unverified number, India not enabled in geo permissions, or wrong SID/token |
| Live link does not open | `cloudflared` not installed, or no internet on the hotspot |
| Wrong or no BPM | Hold the sensor steadily with light pressure; keep the wrist still |
| Microphone error in caption mode | Run `--list-mics` and pass `--mic <number>` |
| No sound | Check the Bluetooth speaker is the default output and `espeak-ng` is installed |

---

## Security and privacy

- **Never commit credentials.** Keep the Twilio SID and token, the Wi-Fi password, and any Telegram token out of Git. Use placeholders in the repository, or load them from environment variables or an untracked file.
- The live camera page is protected only by a long random token that changes every SOS and works only while SOS is active. Anyone with the link can watch, so share it only with trusted contacts.
- SOS recordings, transcripts and the dataset contain personal data (video, speech, hands). The included `.gitignore` excludes them from Git.
- Captions and sign recognition run **offline on the device**. Only SOS uses the internet.

---

## Limitations

- **Not a certified safety or medical device.** Do not rely on it as the only aid for navigation or emergencies.
- Obstacle distances are **estimates** from box size and typical object heights, and are unreliable for objects outside the 80 COCO classes. There is no depth sensor, and nothing detects stairs, kerbs or holes.
- Sign recognition covers only the signs you trained, one hand at a time, and static signs, not full sign-language sentences.
- Caption accuracy depends on microphone quality, noise and accent.
- The pulse sensor is for **monitoring only**. Movement and loose contact cause wrong readings.
- SOS depends on the phone hotspot having mobile data. GPS needs a clear sky. The free Cloudflare tunnel has no uptime guarantee. Twilio trial accounts have restrictions, and SMS delivery in India can be delayed because of sender regulations.
- Tested as a prototype only; behaviour in real-world conditions has not been evaluated.

---

## Future work

- Depth sensing (ultrasonic or ToF) for reliable obstacle distance.
- Dynamic signs and sentence-level sign recognition.
- A GSM module (SIM800L) for SMS without internet.
- Automatic alert for abnormal heart rate or a detected fall.
- Mobile app for contacts and live status, and a battery and charging design for daily wear.
- Multi-language captions and speech output.

---

## Acknowledgements

[MediaPipe](https://developers.google.com/mediapipe), [Vosk](https://alphacephei.com/vosk/), [scikit-learn](https://scikit-learn.org/), [OpenCV](https://opencv.org/), [espeak-ng](https://github.com/espeak-ng/espeak-ng), [U8g2](https://github.com/olikraus/u8g2), [Twilio](https://www.twilio.com/), [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/).

## License

Add a license of your choice (for example MIT) as a `LICENSE` file.
