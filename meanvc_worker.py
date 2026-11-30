"""MeanVC2 worker process (runs in the MeanVC2 environment, launched by neural.py).

Modes
  stream                       live: mic -> MeanVC2 -> hybrid DSP -> output (+ monitor)
  render PACK IN OUT [json]    convert a recording (Record & play, A/B preview)
  prepare PACK_DIR...          compute speaker embeddings for prepared voice packs
  benchmark [json]             measure real-time performance on this computer

Messages to the app are single lines on stdout prefixed with PREFIX (JSON).
Live control arrives as JSON lines on stdin.

Real-time rules: audio callbacks only copy into preallocated FIFOs; model
inference, file I/O, logging and IPC all happen on other threads.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PREFIX = "VOICE_MORPH "
SR = 16000


def report(state: str, detail: str = "", **extra) -> None:
    print(PREFIX + json.dumps({"state": state, "detail": detail, **extra}), flush=True)


def load_embedding(pack: str):
    import numpy as np

    manifest = json.loads((Path(pack) / "manifest.json").read_text(encoding="utf-8"))
    info = manifest.get("speaker", {}).get("meanvc2")
    if not info:
        raise FileNotFoundError(f"{manifest.get('name', pack)} has no MeanVC2 voice yet. Run voice-pack preparation.")
    emb = np.load(Path(pack) / info["file"])
    if emb.shape != (256,) or not np.isfinite(emb).all():
        raise ValueError(f"Corrupted speaker embedding in {pack}")
    return emb


def process_stats():
    try:
        import psutil

        p = psutil.Process()
        return p, p.cpu_percent(None)
    except Exception:
        return None, None


def percentiles(values) -> dict:
    import numpy as np

    if not values:
        return {}
    a = np.asarray(values)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


# ----------------------------------------------------------------------------- devices
def find_device(sd, host: str, name: str, kind: str):
    apis = sd.query_hostapis()
    host_idx = next((i for i, api in enumerate(apis) if api["name"] == host), None)
    if host_idx is None:
        raise RuntimeError(f"Audio driver {host!r} is unavailable.")
    key = f"max_{kind}_channels"
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == host_idx and d["name"] == name and d[key] > 0:
            return i, d
    raise RuntimeError(f"The selected {kind} device {name!r} is unavailable (disconnected?).")


def open_stream(sd, kind, device, host, rate, block, callback, channels):
    extra = sd.WasapiSettings(auto_convert=True) if "WASAPI" in host else None
    cls = sd.InputStream if kind == "input" else sd.OutputStream
    return cls(device=device, channels=channels, samplerate=rate, blocksize=block, dtype="float32",
               latency="low", callback=callback, extra_settings=extra)


class Resampler:
    """Stateful streaming resampler (soxr), identity when rates match."""

    def __init__(self, src: int, dst: int):
        self.same = src == dst
        if not self.same:
            import soxr

            self.stream = soxr.ResampleStream(src, dst, 1, dtype="float32", quality="HQ")

    def __call__(self, x):
        return x if self.same else self.stream.resample_chunk(x)


class OutputPump:
    """Feeds one output device from a 16 kHz FIFO, resampling if the device needs another rate."""

    def __init__(self, fifo, gain: float, rate: int):
        import numpy as np

        self.np = np
        self.fifo, self.gain, self.rate = fifo, gain, rate
        self.rs = Resampler(SR, rate)
        self.pending = np.zeros(0, np.float32)

    def callback(self, outdata, frames, _t, _status):
        np = self.np
        if self.rate == SR:
            y = self.fifo.pop(frames)
        else:  # pull 10 ms steps of 16 kHz audio until the device block is covered
            while len(self.pending) < frames:
                chunk = self.rs(self.fifo.pop(160))
                if not len(chunk):
                    break
                self.pending = np.concatenate((self.pending, chunk))
            y = np.zeros(frames, np.float32)
            n = min(frames, len(self.pending))
            y[:n], self.pending = self.pending[:n], self.pending[n:]
        outdata[:] = (y * self.gain)[:, None] if self.gain != 1.0 else y[:, None]


# ----------------------------------------------------------------------------- live
class LiveSession:
    def __init__(self, cfg: dict):
        import numpy as np
        import sounddevice as sd

        import engine as dsp
        from meanvc_runtime import StreamingConverter

        self.np, self.sd, self.dsp = np, sd, dsp
        self.cfg = cfg
        self.lock = threading.Lock()
        self.running = True
        self.pending_pack = None
        self.pending_effects = None
        report("loading", "Loading MeanVC2 (CPU)…")
        t0 = time.perf_counter()
        self.conv = StreamingConverter(cfg.get("model", "40ms"), threads=int(cfg.get("threads", 1)),
                                       block=int(cfg.get("block", 1280)), steps=int(cfg.get("steps", 2)),
                                       backend=cfg.get("backend", "auto"))
        self.conv.set_speaker(load_embedding(cfg["pack"]))
        for _ in range(4):  # warm up every path (PyTorch fill-up steps and the ONNX steady state)
            self.conv.process(np.zeros(self.conv.block, np.float32))
        self.conv.reset()
        self.load_s = time.perf_counter() - t0
        self.chain = dsp.VoiceChain(SR, cfg.get("effects") or {})
        self.gate_thr = 10 ** (float(cfg.get("gate_db", -50)) / 20)
        self.in_gain = 10 ** (float(cfg.get("input_gain_db", 0)) / 20)
        self.idle_skip = bool(cfg.get("idle_skip", True))
        self.dc = dsp.Biquad(SR)
        self.dc.set("highpass", 60.0)

    def control(self, msg: dict):
        if "pack" in msg:
            self.pending_pack = msg["pack"]
        if "effects" in msg:
            self.pending_effects = msg["effects"]
        if "gate_db" in msg:
            self.gate_thr = 10 ** (float(msg["gate_db"]) / 20)
        if "input_gain_db" in msg:
            self.in_gain = 10 ** (float(msg["input_gain_db"]) / 20)

    def run(self):
        np, sd, cfg = self.np, self.sd, self.cfg
        host = cfg["host"]
        mic_idx, mic = find_device(sd, host, cfg["mic"], "input")
        out_idx, out = find_device(sd, host, cfg["output"], "output")
        outputs = [(out_idx, out, 1.0)]
        if cfg.get("monitor") and cfg["monitor"] != cfg["output"]:
            mon_idx, mon = find_device(sd, host, cfg["monitor"], "output")
            outputs.append((mon_idx, mon, float(cfg.get("monitor_gain", 0.8))))
        block = self.conv.block
        prebuffer = int(SR * float(cfg.get("prebuffer_ms", 60)) / 1000)
        in_fifo = self.dsp.SampleFifo(SR * 4, max_latency=SR * 2)
        out_fifos = [self.dsp.SampleFifo(SR * 4, max_latency=prebuffer + block * 3, prime=prebuffer)
                     for _ in outputs]
        wake = threading.Event()
        self.in_level = 0.0
        self.out_level = 0.0

        # Try 16 kHz directly (driver resamples); fall back to the device's native rate + soxr.
        def open_all(rate_in, rate_out_list):
            streams = []
            in_rs = Resampler(rate_in, SR)

            def in_cb(indata, frames, _t, status):
                x = indata[:, 0]
                self.in_level = float(np.abs(x).max()) if frames else 0.0
                in_fifo.push(x if rate_in == SR else in_rs(x.copy()))
                wake.set()

            streams.append(open_stream(sd, "input", mic_idx, host, rate_in, int(rate_in * 0.01), in_cb, 1))
            for (idx, dev, gain), fifo, rate in zip(outputs, out_fifos, rate_out_list):
                pump = OutputPump(fifo, gain, rate)
                ch = min(2, dev["max_output_channels"])
                streams.append(open_stream(sd, "output", idx, host, rate, int(rate * 0.01), pump.callback, ch))
            return streams

        try:
            streams = open_all(SR, [SR] * len(outputs))
            for s in streams:
                s.start()
        except Exception:
            for s in locals().get("streams", []):
                s.close()
            rates = [int(d["default_samplerate"]) for _, d, _ in outputs]
            streams = open_all(int(mic["default_samplerate"]), rates)
            for s in streams:
                s.start()
        self.streams = streams

        threading.Thread(target=self._inference, args=(in_fifo, out_fifos, wake), daemon=True).start()
        report("running", f"MeanVC2 live · {self.conv.model} model · {self.conv.backend.upper()} · "
               f"loaded in {self.load_s:.1f}s", backend=self.conv.backend, note=self.conv.backend_note)
        self._monitor(in_fifo, out_fifos)

    def _inference(self, in_fifo, out_fifos, wake):
        np = self.np
        block = self.conv.block
        x = np.zeros(block, np.float32)
        silent_for = 0.0
        idle = False
        self.times = deque(maxlen=600)
        self.idle_blocks = 0
        self.blocks = 0
        try:
            while self.running:
                wake.wait(0.05)
                wake.clear()
                while self.running and in_fifo.read_exact(x):
                    t0 = time.perf_counter()
                    if self.pending_pack:
                        pack, self.pending_pack = self.pending_pack, None
                        self.conv.set_speaker(load_embedding(pack))
                        report("running", "Character voice switched.", switched=pack)
                    if self.pending_effects is not None:
                        self.chain.update(self.pending_effects)
                        self.pending_effects = None
                    y_in = self.dc.process(x * self.in_gain).astype(np.float32)
                    loud = float(np.abs(y_in).max()) >= self.gate_thr
                    silent_for = 0.0 if loud else silent_for + block / SR
                    if self.idle_skip and silent_for > 0.8:
                        # Nobody is talking: skip the model entirely and keep the clock with silence.
                        if not idle:
                            idle = True
                        y = np.zeros(block, np.float32)
                        self.idle_blocks += 1
                    else:
                        if idle:
                            self.conv.reset()  # fresh stream state for the new utterance
                            idle = False
                        y = self.conv.process(y_in)
                        if len(y):
                            y = self.chain.process(y).astype(np.float32)
                        self.times.append((time.perf_counter() - t0) * 1000)
                    self.out_level = float(np.abs(y).max()) if len(y) else 0.0
                    for f in out_fifos:
                        f.push(y)
                    self.blocks += 1
        except Exception as error:  # surfaced to the app, which falls back to classic
            report("fatal", f"MeanVC2 stopped: {error}")
            self.running = False

    def _monitor(self, in_fifo, out_fifos):
        np = self.np
        proc, _ = process_stats()
        block_ms = self.conv.block / 16
        algo = self.conv.algorithmic_latency_ms
        stream_lat = sum(s.latency if isinstance(s.latency, float) else s.latency[0]
                         for s in self.streams[:2]) * 1000
        strikes = 0
        while self.running:
            time.sleep(1.0)
            times = list(getattr(self, "times", []))[-100:]
            st = out_fifos[0].take_stats()
            pct = percentiles(times)
            rtf = (sum(times) / (len(times) * block_ms)) if times else 0.0
            depth_ms = st["depth"] / 16
            if st["underruns"]:
                # Adaptive safety buffer: trade a little latency for no dropouts (max 300 ms).
                for f in out_fifos:
                    f.prime = min(f.prime + 320, int(0.3 * SR))
                    f.max_latency = f.prime + self.conv.block * 3
            stats = {"block_ms": block_ms, "rtf": round(rtf, 3), "underruns": st["underruns"],
                     "prebuffer_ms": round(out_fifos[0].prime / 16, 0),
                     "overruns": st["overruns"], "buffer_ms": round(depth_ms, 1),
                     "latency_ms": round(algo + pct.get("median", 0) + depth_ms + stream_lat, 0),
                     "algorithmic_ms": algo, "in_level": self.in_level, "out_level": self.out_level,
                     "idle": getattr(self, "idle_blocks", 0), **{k: round(v, 1) for k, v in pct.items()}}
            if proc:
                stats["cpu_percent"] = round(proc.cpu_percent(None), 1)
                stats["rss_mb"] = round(proc.memory_info().rss / 2 ** 20, 0)
            report("stats", "", stats=stats)
            # sustained overload -> tell the app so it can fall back to classic effects
            bad = rtf > 0.95 or st["underruns"] > 2
            strikes = strikes + 1 if bad and times else 0
            if strikes >= 3:
                report("overload", "This computer can't keep up with MeanVC2 right now.", stats=stats)
                strikes = -10  # report again only if it persists
            for s in self.streams:
                if not s.active:
                    raise RuntimeError("An audio device stopped (disconnected?).")

    def stop(self):
        self.running = False
        for s in getattr(self, "streams", []):
            try:
                s.stop()
                s.close()
            except Exception:
                pass


def run_stream():
    cfg = json.loads(sys.stdin.readline())
    session = LiveSession(cfg)

    def read_control():
        for line in sys.stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("stop"):
                break
            session.control(msg)
        session.running = False

    threading.Thread(target=read_control, daemon=True).start()
    try:
        session.run()
    finally:
        session.stop()


# ----------------------------------------------------------------------------- render
def render(pack: str, in_path: str, out_path: str, options: dict | None = None):
    import numpy as np
    import soundfile as sf

    import engine as dsp
    import voice_pack
    from meanvc_runtime import StreamingConverter

    options = options or {}
    audio, rate = sf.read(in_path, dtype="float32", always_2d=True)
    x = voice_pack.to_mono16k(audio, rate)
    conv = StreamingConverter(options.get("model", "120ms"), steps=int(options.get("steps", 2)),
                              block=options.get("block"), backend=options.get("backend", "auto"))
    conv.set_speaker(load_embedding(pack))
    t0 = time.perf_counter()
    y = conv.convert(x)
    if options.get("effects"):
        y = dsp.VoiceChain(SR, options["effects"]).process(y)
    if not np.isfinite(y).all():
        raise RuntimeError("MeanVC2 produced invalid audio.")
    sf.write(out_path, np.clip(y, -1, 1).astype(np.float32), SR)
    report("done", f"Converted {len(x) / SR:.1f}s in {time.perf_counter() - t0:.1f}s")


# ----------------------------------------------------------------------------- prepare
def file_hash(path: Path) -> str:
    """sha256 of a (large) model file, cached by size+mtime next to it."""
    cache_file = path.parent / "hashes.json"
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    st = path.stat()
    key = f"{path.name}:{st.st_size}:{int(st.st_mtime)}"
    if key not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        cache[key] = h.hexdigest()
        cache_file.write_text(json.dumps(cache, indent=2))
    return cache[key]


def prepare(dirs: list[str]):
    import numpy as np
    import soundfile as sf

    import voice_pack
    from meanvc_runtime import CKPTS, SPEAKER_FILES, SpeakerEncoder

    model_hash = file_hash(CKPTS / SPEAKER_FILES[0])[:16]
    todo = [Path(d) for d in dirs if not voice_pack.speaker_current(Path(d), "meanvc2", model_hash)]
    report("preparing", f"{len(todo)} of {len(dirs)} characters need a MeanVC2 voice", total=len(todo))
    if not todo:
        for d in dirs:
            voice_pack.validate(Path(d))
        return
    encoder = SpeakerEncoder()
    for i, d in enumerate(todo, 1):
        try:
            manifest = voice_pack.read_json(d / "manifest.json")
            ref, rate = sf.read(d / "reference.wav", dtype="float32")
            whole = encoder.embed(ref)
            parts = []
            for seg in manifest["segments"]:
                piece = ref[seg["ref_start"]:seg["ref_end"]]
                if len(piece) >= 0.8 * SR:
                    parts.append(encoder.embed(piece))
                if len(parts) >= 6:
                    break
            cos = [float(p @ whole / (np.linalg.norm(p) * np.linalg.norm(whole) + 1e-9)) for p in parts]
            np.save(d / "speaker_meanvc2.npy", whole.astype(np.float32))
            manifest = voice_pack.read_json(d / "manifest.json")
            manifest.setdefault("speaker", {})["meanvc2"] = {
                "file": "speaker_meanvc2.npy", "model_sha": model_hash,
                "reference_key": voice_pack.reference_key(d),
                "consistency": round(float(np.mean(cos)), 3) if cos else None, "segments_checked": len(cos)}
            voice_pack.write_json(d / "manifest.json", manifest)
            result = voice_pack.validate(d)
            report("prepared", manifest.get("name", d.name), index=i, ok=result["ok"])
        except Exception as error:
            report("prepare_failed", f"{d.name}: {error}", index=i)


# ----------------------------------------------------------------------------- benchmark
def synthetic_speech(seconds: float, seed: int = 0):
    """Voice-like test signal: glottal-ish harmonics with vibrato, syllables and pauses."""
    import numpy as np

    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 120 + 25 * np.sin(2 * np.pi * 0.7 * t) + 8 * np.sin(2 * np.pi * 5 * t)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    voice = sum(np.sin(k * ph) / k ** 1.2 for k in range(1, 40))
    env = (np.sin(2 * np.pi * 3.5 * t) > -0.3) * (np.sin(2 * np.pi * 0.25 * t) > -0.8)
    return (0.15 * voice * env + 0.003 * rng.standard_normal(len(t))).astype(np.float32)


def benchmark(options: dict):
    import multiprocessing as mp
    import platform

    import numpy as np
    import torch

    from meanvc_runtime import StreamingConverter

    seconds = float(options.get("seconds", 12))
    load = int(options.get("background_load", 0))
    profiles = options.get("profiles") or [
        {"name": "Low Latency", "model": "40ms", "block": 1280, "steps": 1},
        {"name": "Balanced", "model": "40ms", "block": 1280, "steps": 2},
        {"name": "Maximum Quality", "model": "120ms", "block": 2560, "steps": 2},
    ]
    info = {"cpu": platform.processor(), "logical_cpus": os.cpu_count(),
            "simd": torch.backends.cpu.get_cpu_capability(), "torch": torch.__version__}
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
        proc = psutil.Process()
    except Exception:
        proc = None
    try:
        import onnxruntime

        info["onnxruntime"] = onnxruntime.__version__
    except Exception:
        pass
    hogs = [mp.Process(target=_busy, daemon=True) for _ in range(load)]
    for h in hogs:
        h.start()
    speech = synthetic_speech(seconds)
    rng = np.random.default_rng(0)
    emb = (rng.standard_normal(256) * 0.5).astype(np.float32)
    results = []
    try:
        for prof in profiles:
            t0 = time.perf_counter()
            conv = StreamingConverter(prof["model"], block=prof["block"], steps=prof["steps"],
                                      backend=options.get("backend", "auto"))
            conv.set_speaker(emb)
            for _ in range(4):
                conv.process(np.zeros(conv.block, np.float32))
            conv.reset()
            load_s = time.perf_counter() - t0
            times = []
            for i in range(0, len(speech) - conv.block + 1, conv.block):
                s = time.perf_counter()
                conv.process(speech[i:i + conv.block])
                times.append((time.perf_counter() - s) * 1000)
            block_ms = conv.block / 16
            pct = percentiles(times)
            res = {**prof, "backend": conv.backend, "load_s": round(load_s, 2), "block_ms": block_ms,
                   "rtf": round(sum(times) / (len(times) * block_ms), 3),
                   "deadline_misses": int(sum(t > block_ms for t in times)),
                   "algorithmic_ms": conv.algorithmic_latency_ms,
                   **{k: round(v, 1) for k, v in pct.items()}}
            res["est_latency_ms"] = round(conv.algorithmic_latency_ms + pct["p99"] + 30, 0)
            if proc:
                res["rss_mb"] = round(proc.memory_info().rss / 2 ** 20, 0)
            results.append(res)
            report("benchmark_step", prof["name"], result=res)
            del conv
    finally:
        for h in hogs:
            h.terminate()
    report("benchmark", "done", info=info, results=results, background_load=load)


def _busy():
    x = 0
    while True:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "stream"
    try:
        if mode == "stream":
            run_stream()
        elif mode == "render":
            render(sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5]) if len(sys.argv) > 5 else None)
        elif mode == "prepare":
            prepare(sys.argv[2:])
        elif mode == "benchmark":
            benchmark(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
        else:
            raise SystemExit(f"unknown mode {mode}")
    except Exception as exc:
        report("fatal", str(exc))
        raise
