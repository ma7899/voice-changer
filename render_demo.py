"""Run a WAV recording through every character so you can hear them without a mic.

    python render_demo.py my_voice.wav      -> writes demo_out/<character>.wav
"""
import os
import sys
import wave

import numpy as np

import characters
import engine


def read_wav(path):
    with wave.open(path, "rb") as w:
        fs, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise SystemExit("Please use a 16-bit PCM WAV file.")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768
    return fs, x.reshape(-1, ch).mean(axis=1)


def write_wav(path, fs, y):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "sample.wav"
    fs, x = read_wav(src)
    os.makedirs("demo_out", exist_ok=True)
    block = int(fs / 100)
    for c in characters.all_characters():
        chain = engine.VoiceChain(fs, c["params"])
        y = np.concatenate([chain.process(x[i:i + block]) for i in range(0, len(x), block)])
        name = "".join(ch for ch in c["name"] if ch.isalnum() or ch in " -_").strip()
        out = os.path.join("demo_out", f"{name}.wav")
        write_wav(out, fs, y)
        print("wrote", out)


if __name__ == "__main__":
    main()
