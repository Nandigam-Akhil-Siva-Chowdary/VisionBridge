# speech.py -- speaks through the system default audio output (your Bluetooth speaker)

import subprocess


class Speaker:
    def __init__(self, rate=155, volume=200):
        self.rate = str(rate)
        self.volume = str(volume)
        self.proc = None

    def busy(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.busy():
            self.proc.terminate()

    def say(self, text, urgent=False):
        """Returns True if speech started. Urgent speech interrupts whatever is playing;
        normal speech is skipped if something is already being spoken."""
        if self.busy():
            if not urgent:
                return False
            self.stop()
        try:
            self.proc = subprocess.Popen(
                ["espeak-ng", "-s", self.rate, "-a", self.volume, text],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return True
        except FileNotFoundError:
            print("espeak-ng not installed: sudo apt install -y espeak-ng")
            return False