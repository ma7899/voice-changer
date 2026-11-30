r"""Real-time voice-changing DSP engine and audio routing.

Signal path:
    real microphone -> [InputStream callback: VoiceChain] -> FIFO -> OutputStream (virtual cable)
                                                             \-> FIFO -> OutputStream (monitor, optional)

Everything is vectorised with numpy so a 10 ms block costs well under 1 ms of CPU.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
from scipy.signal import lfilter

try:
    import sounddevice as sd
except Exception:  # allows the DSP to be imported/tested without PortAudio
    sd = None


# --------------------------------------------------------------------------------------
# Parameter schema: (key, label, min, max, default, resolution)
# The GUI builds its sliders from this list, presets only need to list what they change.
# --------------------------------------------------------------------------------------
PARAMS = [
    ("input_gain_db", "Mic gain (dB)", -12.0, 24.0, 0.0, 0.5),
    ("gate_db", "Noise gate (dB)", -90.0, -20.0, -60.0, 1.0),
    ("pitch", "Pitch (semitones)", -12.0, 12.0, 0.0, 0.5),
    ("main_mix", "Main voice level", 0.0, 1.0, 1.0, 0.05),
    ("sub_pitch", "Low layer pitch", -24.0, 0.0, -12.0, 0.5),
    ("sub_mix", "Low layer level", 0.0, 1.0, 0.0, 0.05),
    ("high_pitch", "High layer pitch", 0.0, 24.0, 12.0, 0.5),
    ("high_mix", "High layer level", 0.0, 1.0, 0.0, 0.05),
    ("growl_rate", "Growl speed (Hz)", 5.0, 80.0, 30.0, 1.0),
    ("growl_depth", "Growl amount", 0.0, 1.0, 0.0, 0.05),
    ("ring_freq", "Robot ring freq (Hz)", 10.0, 400.0, 60.0, 1.0),
    ("ring_mix", "Robot ring amount", 0.0, 1.0, 0.0, 0.05),
    ("drive", "Distortion", 1.0, 12.0, 1.0, 0.1),
    ("bits", "Bit depth (16 = off)", 3.0, 16.0, 16.0, 1.0),
    ("low_db", "Bass (dB)", -12.0, 12.0, 0.0, 0.5),
    ("mid_freq", "Mid freq (Hz)", 300.0, 4000.0, 1200.0, 50.0),
    ("mid_db", "Mid (dB)", -12.0, 12.0, 0.0, 0.5),
    ("high_db", "Treble (dB)", -12.0, 12.0, 0.0, 0.5),
    ("highpass", "Low cut (Hz)", 20.0, 1000.0, 70.0, 10.0),
    ("lowpass", "High cut (Hz)", 1500.0, 20000.0, 16000.0, 100.0),
    ("echo_ms", "Echo time (ms)", 20.0, 800.0, 200.0, 5.0),
    ("echo_feedback", "Echo repeats", 0.0, 0.85, 0.3, 0.05),
    ("echo_mix", "Echo level", 0.0, 1.0, 0.0, 0.05),
    ("reverb_size", "Reverb size", 0.0, 1.0, 0.5, 0.05),
    ("reverb_mix", "Reverb level", 0.0, 1.0, 0.0, 0.05),
    ("output_gain_db", "Output gain (dB)", -24.0, 12.0, 0.0, 0.5),
]
DEFAULTS = {p[0]: p[4] for p in PARAMS}


def full_params(partial: dict) -> dict:
    p = dict(DEFAULTS)
    p.update({k: float(v) for k, v in partial.items() if k in DEFAULTS})
    return p


def _pow2_at_least(n: int) -> int:
    return 1 << int(math.ceil(math.log2(max(2, n))))


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------
class Biquad:
    """RBJ audio-EQ-cookbook biquad that keeps its state across blocks."""

    def __init__(self, fs: float):
        self.fs = fs
        self.b = np.array([1.0, 0.0, 0.0])
        self.a = np.array([1.0, 0.0, 0.0])
        self.zi = np.zeros(2)
        self.key = None
        self.bypass = True

    def set(self, kind: str, f0: float, gain_db: float = 0.0, q: float = 0.707):
        key = (kind, round(f0, 2), round(gain_db, 2), q)
        if key == self.key:
            return
        self.key = key
        fs = self.fs
        f0 = min(max(f0, 10.0), 0.45 * fs)
        A = 10 ** (gain_db / 40.0)
        w0 = 2 * math.pi * f0 / fs
        cw, sw = math.cos(w0), math.sin(w0)
        alpha = sw / (2 * q)
        sA = math.sqrt(A)
        if kind == "lowpass":
            b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
            a = [1 + alpha, -2 * cw, 1 - alpha]
        elif kind == "highpass":
            b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
            a = [1 + alpha, -2 * cw, 1 - alpha]
        elif kind == "peak":
            b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
            a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
        elif kind == "lowshelf":
            alpha = sw / 2 * math.sqrt(2)
            b = [A * ((A + 1) - (A - 1) * cw + 2 * sA * alpha),
                 2 * A * ((A - 1) - (A + 1) * cw),
                 A * ((A + 1) - (A - 1) * cw - 2 * sA * alpha)]
            a = [(A + 1) + (A - 1) * cw + 2 * sA * alpha,
                 -2 * ((A - 1) + (A + 1) * cw),
                 (A + 1) + (A - 1) * cw - 2 * sA * alpha]
        elif kind == "highshelf":
            alpha = sw / 2 * math.sqrt(2)
            b = [A * ((A + 1) + (A - 1) * cw + 2 * sA * alpha),
                 -2 * A * ((A - 1) + (A + 1) * cw),
                 A * ((A + 1) + (A - 1) * cw - 2 * sA * alpha)]
            a = [(A + 1) - (A - 1) * cw + 2 * sA * alpha,
                 2 * ((A - 1) - (A + 1) * cw),
                 (A + 1) - (A - 1) * cw - 2 * sA * alpha]
        else:
            raise ValueError(kind)
        a0 = a[0]
        self.b = np.array(b) / a0
        self.a = np.array(a) / a0
        self.bypass = False

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.bypass:
            return x
        y, self.zi = lfilter(self.b, self.a, x, zi=self.zi)
        return y


class PitchShifter:
    """Two-tap delay-line pitch shifter with correlation-aligned splices (WSOLA style).

    Two read taps sweep through a delay line at speed `ratio` and crossfade with
    complementary sin^2 gains. Whenever a tap restarts (at zero gain) its new
    position is chosen to be in phase with the other tap, which removes the
    warble/cancellation of a naive delay-line shifter. Latency ~20-30 ms.
    Shifting down also lowers the formants, which is what makes monsters sound big.
    """

    def __init__(self, fs: float, semitones: float = 0.0, window_ms: float = 40.0,
                 search_ms: float = 12.0, corr_ms: float = 8.0, max_block: int = 8192):
        self.W = int(fs * window_ms / 1000)
        self.S = int(fs * search_ms / 1000)
        self.C = int(fs * corr_ms / 1000)
        self.size = _pow2_at_least(self.W + self.S + self.C + max_block + 16)
        self.mask = self.size - 1
        self.buf = np.zeros(self.size)
        self.now = 0
        self.phi = [0.0, 0.5]
        self.ratio = None
        self.set_semitones(semitones)

    def _reset_delays(self):
        down = self.ratio < 1.0
        self.d = [1.0 + self.W * (p if down else 1.0 - p) for p in self.phi]

    def set_semitones(self, st: float):
        new = min(4.0, max(0.25, 2.0 ** (st / 12.0)))
        old = self.ratio
        self.ratio = new
        if old is None or (old < 1.0) != (new < 1.0):
            self._reset_delays()

    def _choose_delay(self, t: int, at: int) -> float:
        """New delay for tap t (restarting at absolute time `at`), phase-aligned to the other tap."""
        nominal = 1 if self.ratio < 1.0 else 1 + self.W
        S, C = self.S, self.C
        d_other = int(round(self.d[1 - t]))
        ref = self.buf[(at - d_other - C + np.arange(C)) & self.mask]
        region = self.buf[(at - nominal - S - C + np.arange(S + C)) & self.mask]
        corr = np.correlate(region, ref, "valid")  # len S+1, offset o <-> shift s = S - o
        c2 = np.concatenate(([0.0], np.cumsum(region * region)))
        energy = c2[C:] - c2[:-C]
        score = corr / np.sqrt(energy + 1e-9)
        o = int(np.argmax(score))
        return float(nominal + (S - o))

    def process(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        self.buf[(self.now + np.arange(n)) & self.mask] = x
        out = np.zeros(n)
        inc = abs(1.0 - self.ratio) / self.W
        dd = 1.0 - self.ratio
        j = 0
        while j < n:
            seg = n - j
            if inc > 0:
                for p in self.phi:
                    seg = min(seg, max(1, int(math.ceil((1.0 - p) / inc))))
            ar = np.arange(seg)
            base = self.now + j + ar
            for t in (0, 1):
                ph = self.phi[t] + inc * ar
                pos = base - np.maximum(self.d[t] + dd * ar, 1.0)
                i0 = np.floor(pos)
                frac = pos - i0
                i0 = i0.astype(np.int64)
                a = self.buf[i0 & self.mask]
                b = self.buf[(i0 + 1) & self.mask]
                out[j:j + seg] += (a + (b - a) * frac) * np.sin(np.pi * ph) ** 2
                self.phi[t] += inc * seg
                self.d[t] += dd * seg
            j += seg
            for t in (0, 1):
                if self.phi[t] >= 1.0 - 1e-9:
                    self.phi[t] = max(0.0, self.phi[t] - 1.0)
                    self.d[t] = self._choose_delay(t, self.now + j)
        self.now += n
        return out


class FeedbackComb:
    """y[n] = x[n] + g * lowpass(y[n-D]). Vectorised in chunks no longer than D."""

    def __init__(self, max_delay: int, max_block: int = 8192):
        self.size = _pow2_at_least(max_delay + max_block + 2)
        self.mask = self.size - 1
        self.buf = np.zeros(self.size)
        self.w = 0
        self.D = max(1, max_delay // 2)
        self.g = 0.0
        self.damp = 0.0
        self.lp_zi = np.zeros(1)

    def set(self, delay: int, g: float, damp: float = 0.0):
        self.D = int(min(max(1, delay), self.size - 8194))
        self.g = g
        self.damp = damp

    def process(self, x: np.ndarray, return_delayed: bool = False) -> np.ndarray:
        n = len(x)
        out = np.empty(n)
        i = 0
        while i < n:
            m = min(self.D, n - i)
            idx = (self.w + np.arange(m)) & self.mask
            past = self.buf[(idx - self.D) & self.mask]
            if self.damp > 0:
                past, self.lp_zi = lfilter([1 - self.damp], [1, -self.damp], past, zi=self.lp_zi)
            y = x[i:i + m] + self.g * past
            self.buf[idx] = y
            out[i:i + m] = past if return_delayed else y
            self.w = (self.w + m) & self.mask
            i += m
        return out


class Allpass:
    """Schroeder allpass: v = x + g v[n-D]; y = -g v + v[n-D]."""

    def __init__(self, delay: int, g: float = 0.5, max_block: int = 8192):
        self.D = delay
        self.g = g
        self.size = _pow2_at_least(delay + max_block + 2)
        self.mask = self.size - 1
        self.buf = np.zeros(self.size)
        self.w = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        out = np.empty(n)
        i = 0
        while i < n:
            m = min(self.D, n - i)
            idx = (self.w + np.arange(m)) & self.mask
            past = self.buf[(idx - self.D) & self.mask]
            v = x[i:i + m] + self.g * past
            self.buf[idx] = v
            out[i:i + m] = -self.g * v + past
            self.w = (self.w + m) & self.mask
            i += m
        return out


class Reverb:
    """Small Freeverb-style reverb: 4 parallel damped combs + 2 allpasses."""

    COMBS = (1116, 1188, 1277, 1356)
    ALLPASSES = (556, 441)

    def __init__(self, fs: float):
        s = fs / 44100.0
        self.combs = [FeedbackComb(int(d * s) + 1) for d in self.COMBS]
        for c, d in zip(self.combs, self.COMBS):
            c.set(int(d * s), 0.8, 0.3)
        self.aps = [Allpass(int(d * s)) for d in self.ALLPASSES]

    def set_size(self, size: float):
        g = 0.7 + 0.28 * size
        for c in self.combs:
            c.g = g
            c.damp = 0.45 - 0.25 * size

    def process(self, x: np.ndarray) -> np.ndarray:
        y = sum(c.process(x) for c in self.combs) * 0.25
        for ap in self.aps:
            y = ap.process(y)
        return y


def soft_limit(x: np.ndarray, knee: float = 0.8) -> np.ndarray:
    a = np.abs(x)
    over = a > knee
    if not over.any():
        return x
    y = x.copy()
    y[over] = np.sign(x[over]) * (knee + (1 - knee) * np.tanh((a[over] - knee) / (1 - knee)))
    return y


# --------------------------------------------------------------------------------------
# The full voice chain
# --------------------------------------------------------------------------------------
class VoiceChain:
    def __init__(self, fs: float, params: dict | None = None):
        self.fs = fs
        self.dc = Biquad(fs)
        self.main = PitchShifter(fs)
        self.sub = PitchShifter(fs)
        self.high = PitchShifter(fs)
        self.eq_low = Biquad(fs)
        self.eq_mid = Biquad(fs)
        self.eq_high = Biquad(fs)
        self.hp = Biquad(fs)
        self.lp = Biquad(fs)
        self.echo = FeedbackComb(int(fs * 0.85))
        self.reverb = Reverb(fs)
        self.growl_phase = 0.0
        self.ring_phase = 0.0
        self.gate_env = 0.0
        self.gate_gain = 1.0
        self.bypass = False
        self.update(params or {})

    def update(self, params: dict):
        p = full_params(params)
        self.p = p
        fs = self.fs
        self.in_gain = 10 ** (p["input_gain_db"] / 20)
        self.out_gain = 10 ** (p["output_gain_db"] / 20)
        self.gate_thr = 10 ** (p["gate_db"] / 20)
        self.dc.set("highpass", 40.0)
        self.main.set_semitones(p["pitch"])
        self.sub.set_semitones(p["pitch"] + p["sub_pitch"])
        self.high.set_semitones(p["pitch"] + p["high_pitch"])
        self.eq_low.set("lowshelf", 220.0, p["low_db"])
        self.eq_mid.set("peak", p["mid_freq"], p["mid_db"], 1.0)
        self.eq_high.set("highshelf", 3500.0, p["high_db"])
        self.hp.set("highpass", p["highpass"])
        self.lp.set("lowpass", p["lowpass"])
        self.echo.set(int(fs * p["echo_ms"] / 1000), p["echo_feedback"], 0.2)
        self.reverb.set_size(p["reverb_size"])

    def _gate(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        peak = float(np.max(np.abs(x))) if n else 0.0
        rel = math.exp(-n / (0.25 * self.fs))  # ~250 ms release
        self.gate_env = max(peak, self.gate_env * rel)
        target = 1.0 if self.gate_env >= self.gate_thr else 0.0
        if target == self.gate_gain:
            return x * target if target == 0.0 else x
        ramp = np.linspace(self.gate_gain, target, n)
        self.gate_gain = target
        return x * ramp

    def process(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float64) * self.in_gain
        if self.bypass:
            return soft_limit(x)
        p = self.p
        n = len(x)
        x = self.dc.process(x)
        x = self._gate(x)

        # pitch + layers (always run the shifters so their buffers stay warm)
        y = self.main.process(x) * p["main_mix"] if p["pitch"] != 0 else x * p["main_mix"]
        if p["sub_mix"] > 0:
            y = y + self.sub.process(x) * p["sub_mix"]
        if p["high_mix"] > 0:
            y = y + self.high.process(x) * p["high_mix"]

        t = np.arange(n) / self.fs
        if p["growl_depth"] > 0:
            ph = self.growl_phase + 2 * np.pi * p["growl_rate"] * t
            # slightly irregular flutter: a fast sine wobbling with a slow one
            mod = 0.5 + 0.5 * np.sin(ph + 0.8 * np.sin(ph * 0.37))
            y = y * (1.0 - p["growl_depth"] * mod)
            self.growl_phase = (self.growl_phase + 2 * np.pi * p["growl_rate"] * n / self.fs) % (2 * np.pi * 100)
        if p["ring_mix"] > 0:
            ph = self.ring_phase + 2 * np.pi * p["ring_freq"] * t
            y = y * (1 - p["ring_mix"]) + y * np.sin(ph) * p["ring_mix"] * 1.4
            self.ring_phase = (self.ring_phase + 2 * np.pi * p["ring_freq"] * n / self.fs) % (2 * np.pi)
        if p["drive"] > 1.0:
            d = p["drive"]
            y = np.tanh(y * d) / math.tanh(d) * (1.0 / (1.0 + 0.08 * d))
        if p["bits"] < 16:
            levels = 2 ** (p["bits"] - 1)
            y = np.round(y * levels) / levels

        y = self.eq_low.process(y)
        if p["mid_db"] != 0:
            y = self.eq_mid.process(y)
        y = self.eq_high.process(y)
        y = self.hp.process(y)
        if p["lowpass"] < 19000:
            y = self.lp.process(y)

        if p["echo_mix"] > 0:
            y = y + self.echo.process(y, return_delayed=True) * p["echo_mix"]
        if p["reverb_mix"] > 0:
            y = y + self.reverb.process(y) * p["reverb_mix"]

        return soft_limit(y * self.out_gain)


# --------------------------------------------------------------------------------------
# Audio I/O
# --------------------------------------------------------------------------------------
class SampleFifo:
    """Thread-safe mono ring FIFO that bridges streams with different block timing."""

    def __init__(self, capacity: int, max_latency: int, prime: int = 0):
        self.buf = np.zeros(capacity, dtype=np.float32)
        self.cap = capacity
        self.max_latency = max_latency
        self.prime = prime  # samples to collect before (re)starting playback; 0 = one pop's worth
        self.r = 0
        self.count = 0
        self.lock = threading.Lock()
        self.primed = False
        self.underruns = 0  # pops that ran dry after playback had started
        self.overruns = 0   # times old audio was dropped to bound latency
        self.depth_sum = 0  # for average buffered latency
        self.depth_pops = 0

    def push(self, x: np.ndarray):
        with self.lock:
            n = len(x)
            if n >= self.cap:
                x = x[-self.cap:]
                n = len(x)
            w = (self.r + self.count) % self.cap
            first = min(n, self.cap - w)
            self.buf[w:w + first] = x[:first]
            self.buf[:n - first] = x[first:]
            self.count += n
            if self.count > self.max_latency:  # drop oldest to keep latency bounded
                drop = self.count - max(self.max_latency // 2, self.prime)
                self.r = (self.r + drop) % self.cap
                self.count -= drop
                self.overruns += 1

    def pop(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        with self.lock:
            if not self.primed:
                if self.count < max(n, self.prime):
                    return out
                self.primed = True
            self.depth_sum += self.count
            self.depth_pops += 1
            m = min(n, self.count)
            first = min(m, self.cap - self.r)
            out[:first] = self.buf[self.r:self.r + first]
            out[first:m] = self.buf[:m - first]
            self.r = (self.r + m) % self.cap
            self.count -= m
            if m < n:
                self.primed = False  # underrun: re-prime to avoid choppy audio
                self.underruns += 1
        return out

    def read_exact(self, out: np.ndarray) -> bool:
        """Fill `out` completely if enough samples are queued (no priming, no padding)."""
        n = len(out)
        with self.lock:
            if self.count < n:
                return False
            first = min(n, self.cap - self.r)
            out[:first] = self.buf[self.r:self.r + first]
            out[first:] = self.buf[:n - first]
            self.r = (self.r + n) % self.cap
            self.count -= n
        return True

    def take_stats(self) -> dict:
        """Counters since the last call (average depth in samples)."""
        with self.lock:
            stats = {"underruns": self.underruns, "overruns": self.overruns,
                     "depth": self.depth_sum / self.depth_pops if self.depth_pops else float(self.count)}
            self.underruns = self.overruns = self.depth_sum = self.depth_pops = 0
        return stats

    def clear(self):
        with self.lock:
            self.r = self.count = 0
            self.primed = False


def list_hostapis():
    return [h["name"] for h in sd.query_hostapis()]


def list_devices(hostapi_name: str, kind: str):
    """Return [(index, name)] for 'input' or 'output' devices of a host API."""
    apis = sd.query_hostapis()
    try:
        api_idx = next(i for i, h in enumerate(apis) if h["name"] == hostapi_name)
    except StopIteration:
        return []
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    return [(i, d["name"]) for i, d in enumerate(sd.query_devices())
            if d["hostapi"] == api_idx and d[key] > 0]


class AudioEngine:
    def __init__(self, samplerate: int = 48000, blocksize: int = 480):
        self.fs = samplerate
        self.block = blocksize
        self.chain = VoiceChain(samplerate)
        self.streams = []
        self.fifos = []
        self.in_level = 0.0
        self.out_level = 0.0
        self.running = False
        self.error = None
        self.proc_ms = np.zeros(500)  # ring of per-block processing times (preallocated)
        self.proc_n = 0

    def stats(self) -> dict:
        """Measured DSP time per block and estimated mic->output latency (ms)."""
        n = min(self.proc_n, len(self.proc_ms))
        if not n or not self.streams:
            return {}
        t = self.proc_ms[:n]
        lat = 0.0
        for st in self.streams[:2]:  # input + main output, as reported by PortAudio
            lat += (st.latency if isinstance(st.latency, float) else st.latency[0]) * 1000
        depth = self.fifos[0].count / self.fs * 1000 if self.fifos else 0.0
        shift = 21.0 if self.chain.p.get("pitch", 0) or self.chain.p.get("sub_mix", 0) \
            or self.chain.p.get("high_mix", 0) else 0.0  # pitch shifter averages half its window
        return {"block_ms": self.block / self.fs * 1000, "median": float(np.median(t)),
                "p99": float(np.percentile(t, 99)), "max": float(t.max()),
                "latency_ms": lat + depth + self.block / self.fs * 1000 + shift}

    def set_params(self, params: dict):
        self.chain.update(params)

    def set_bypass(self, on: bool):
        self.chain.bypass = on

    def _extra(self, dev_idx):
        api = sd.query_hostapis(sd.query_devices(dev_idx)["hostapi"])["name"]
        if "WASAPI" in api:
            return sd.WasapiSettings(auto_convert=True)
        return None

    def start(self, in_dev: int, out_dev: int, monitor_dev: int | None = None, monitor_gain: float = 0.6):
        self.stop()
        self.chain = VoiceChain(self.fs, self.chain.p)
        self.chain.bypass = False
        outputs = [(out_dev, 1.0)]
        if monitor_dev is not None and monitor_dev != out_dev:
            outputs.append((monitor_dev, monitor_gain))
        self.fifos = [SampleFifo(self.fs, max_latency=int(self.fs * 0.08)) for _ in outputs]

        self.proc_n = 0

        def in_cb(indata, frames, time_info, status):
            t0 = time.perf_counter()
            x = indata[:, 0]
            self.in_level = float(np.max(np.abs(x))) if frames else 0.0
            try:
                y = self.chain.process(x).astype(np.float32)
            except Exception as e:  # never kill the audio thread
                self.error = repr(e)
                y = np.zeros(frames, dtype=np.float32)
            self.out_level = float(np.max(np.abs(y))) if frames else 0.0
            self.proc_ms[self.proc_n % len(self.proc_ms)] = (time.perf_counter() - t0) * 1000
            self.proc_n += 1
            for f in self.fifos:
                f.push(y)

        def make_out_cb(fifo, gain):
            def out_cb(outdata, frames, time_info, status):
                y = fifo.pop(frames)
                if gain != 1.0:
                    y = y * gain
                outdata[:] = y[:, None]
            return out_cb

        try:
            ins = sd.InputStream(device=in_dev, channels=1, samplerate=self.fs, blocksize=self.block,
                                 dtype="float32", latency="low", callback=in_cb,
                                 extra_settings=self._extra(in_dev))
            self.streams.append(ins)
            for (dev, gain), fifo in zip(outputs, self.fifos):
                ch = min(2, sd.query_devices(dev)["max_output_channels"])
                st = sd.OutputStream(device=dev, channels=ch, samplerate=self.fs, blocksize=self.block,
                                     dtype="float32", latency="low", callback=make_out_cb(fifo, gain),
                                     extra_settings=self._extra(dev))
                self.streams.append(st)
            for st in self.streams:
                st.start()
        except Exception:
            self.stop()
            raise
        self.running = True

    def stop(self):
        for st in self.streams:
            try:
                st.stop()
                st.close()
            except Exception:
                pass
        self.streams = []
        self.running = False
        self.in_level = self.out_level = 0.0
