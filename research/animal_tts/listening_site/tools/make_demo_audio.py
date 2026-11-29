"""Generate the original, synthetic calibration clips used in the demo."""

from array import array
import math
from pathlib import Path
import random
import sys
import wave


ROOT = Path(__file__).resolve().parents[1] / "studies" / "audio"
RATE = 16000


def write_call(path, duration, pitch, noise, pulse, seed):
    rng = random.Random(seed)
    samples = array("h")
    rumble = 0.0
    phase = 0.0
    for index in range(round(RATE * duration)):
        t = index / RATE
        fraction = t / duration
        envelope = min(t / 0.30, 1.0) * min((duration - t) / 0.65, 1.0)
        flutter = 0.72 + 0.28 * math.sin(math.tau * pulse * t)
        phase += math.tau * pitch * (1.12 - 0.44 * fraction) / RATE
        rumble = 0.93 * rumble + 0.07 * rng.uniform(-1, 1)
        harmonics = math.sin(phase) + 0.43 * math.sin(phase * 2.02)
        harmonics += 0.20 * math.sin(phase * 3.03) + 0.15 * math.sin(phase * 5.06)
        sound = envelope * (flutter * harmonics + noise * rumble)
        samples.append(round(13000 * max(-1.9, min(1.9, sound))))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(samples.tobytes())


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    write_call(ROOT / "demo-01.wav", 2.6, 74, 1.5, 5, 10)
    write_call(ROOT / "demo-02.wav", 2.9, 98, 2.3, 7, 20)
    write_call(ROOT / "demo-03.wav", 2.4, 58, 1.2, 11, 30)
    write_call(ROOT / "demo-04.wav", 2.7, 64, 2.8, 14, 40)
