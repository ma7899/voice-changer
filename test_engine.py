"""Offline checks for the DSP engine: pitch accuracy, stability and real-time speed."""
import time

import numpy as np

import characters
import engine

FS, BLOCK = 48000, 480


def run(chain, x):
    return np.concatenate([chain.process(x[i:i + BLOCK]) for i in range(0, len(x), BLOCK)])


def dominant_freq(y):
    y = y[FS // 2:]  # skip warm-up
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    return np.fft.rfftfreq(len(y), 1 / FS)[np.argmax(spec)]


def test_pitch():
    t = np.arange(FS * 2) / FS
    x = 0.5 * np.sin(2 * np.pi * 220 * t)
    for st, want in ((-12, 110), (-5, 220 * 2 ** (-5 / 12)), (7, 220 * 2 ** (7 / 12)), (12, 440)):
        f = dominant_freq(run(engine.VoiceChain(FS, {"pitch": st, "gate_db": -90}), x))
        assert abs(f - want) / want < 0.02, (st, f, want)
        print(f"pitch {st:+} st: got {f:.1f} Hz, expected {want:.1f} Hz")


def test_presets():
    rng = np.random.default_rng(0)
    t = np.arange(FS * 3) / FS
    f0 = 140 + 20 * np.sin(2 * np.pi * 3 * t)  # voice-ish: harmonic buzz with vibrato + breath
    phase = 2 * np.pi * np.cumsum(f0) / FS
    x = sum(np.sin(k * phase) / k for k in range(1, 30)) * 0.15 + 0.01 * rng.standard_normal(len(t))
    x[FS:FS + FS // 3] = 0  # silence gap for the gate
    for c in characters.BUILTIN:
        chain = engine.VoiceChain(FS, c["params"])
        start = time.perf_counter()
        y = run(chain, x)
        per_block_ms = (time.perf_counter() - start) / (len(x) / BLOCK) * 1000
        assert np.all(np.isfinite(y)) and np.max(np.abs(y)) <= 1.0
        assert per_block_ms < 3.0, per_block_ms  # block is 10 ms of audio
        print(f"{c['name']:<18} peak {np.max(np.abs(y)):.2f}  rms {np.sqrt(np.mean(y**2)):.3f}  "
              f"{per_block_ms:.3f} ms per 10 ms block")


def test_fifo():
    f = engine.SampleFifo(4800, max_latency=3840)
    data = np.arange(1000, dtype=np.float32)
    f.push(data[:480]); f.push(data[480:960])
    out = np.concatenate([f.pop(441), f.pop(441)])
    assert np.array_equal(out, data[:882])
    print("fifo ok")


def test_live_update():
    chain = engine.VoiceChain(FS, {})
    x = np.random.default_rng(1).standard_normal(BLOCK) * 0.1
    for c in characters.BUILTIN:
        chain.update(c["params"])
        assert np.all(np.isfinite(chain.process(x)))
    print("live preset switching ok")


if __name__ == "__main__":
    test_pitch()
    test_presets()
    test_fifo()
    test_live_update()
    print("ALL TESTS PASSED")
