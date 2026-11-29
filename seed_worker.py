"""Run the pinned Seed-VC engine in its own Python environment."""

import io
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import monotonic
from types import SimpleNamespace
from urllib.request import urlopen

from neural import HERE, PREFIX, RUNTIME, SOURCE

SOUND_CDN = "https://huggingface.co/datasets/Sqls1/dota2-sounds/resolve/main/"
MODEL_READY = RUNTIME / "offline-model-ready"


def report(state, detail):
    print(PREFIX + json.dumps({"state": state, "detail": detail}), flush=True)


def reference(hero_id, *, local_only=False):
    import numpy as np
    import soundfile as sf

    heroes = json.loads((HERE / "dota_heroes.json").read_text(encoding="utf-8"))
    hero = next(hero for hero in heroes if hero["id"] == hero_id)
    clips = list(dict.fromkeys([*hero.get("references", []), hero["sample"]]))
    revision = sha256(("v2\n" + "\n".join(clips)).encode()).hexdigest()[:12]
    target = RUNTIME / "references" / f"{hero_id}-{revision}.wav"
    if target.is_file():
        return target
    if local_only:
        raise FileNotFoundError(f"No offline reference for {hero['name']}. Run prepare_voice_pack.py.")
    candidates = []
    for clip in clips:
        url = SOUND_CDN + clip
        cached = HERE / ".media-cache" / sha256(url.encode()).hexdigest()
        try:
            if cached.is_file():
                data = cached.read_bytes()
            else:
                with urlopen(url, timeout=10) as response:
                    data = response.read()
            frames, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        except (OSError, sf.LibsndfileError):
            continue
        mono = frames.mean(axis=1)
        if not mono.size or not np.isfinite(mono).all():
            continue
        active = np.flatnonzero(np.abs(mono) > max(.001, np.max(np.abs(mono)) * .035))
        if not active.size:
            continue
        mono = mono[max(0, active[0] - rate // 20):active[-1] + rate // 20]
        duration = mono.size / rate
        if duration >= .25:
            candidates.append((duration, mono, rate))
        if duration >= 2.7:
            break
    if not candidates:
        raise ValueError(f"The reference for {hero['name']} has insufficient audio.")
    candidates.sort(key=lambda item: item[0], reverse=True)
    duration, mono, rate = candidates[0]
    if duration < 2.5:
        similar_rate = next((audio for _, audio, sr in candidates[1:] if sr == rate), None)
        if similar_rate is not None:
            mono = np.concatenate((mono, np.zeros(rate // 12, dtype=mono.dtype), similar_rate))
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        sf.write(temp_path, mono[:3 * rate], rate, format="WAV")
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)
    return target


def load_engine():
    if MODEL_READY.is_file():
        os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(SOURCE))
    import torch
    from realtime_vc_engine import RealtimeVCEngine

    torch.set_num_threads(min(4, torch.get_num_threads()))
    args = SimpleNamespace(gpu=0, fp16=False, checkpoint_path=None, config_path=None)
    engine = RealtimeVCEngine(args)
    MODEL_READY.touch()
    return engine


def start_monitor(engine, sd, device, host):
    from engine import SampleFifo

    rate = engine.config.samplerate
    fifo = SampleFifo(rate, rate // 8)
    primary_callback = engine._audio_callback

    def copy_output(indata, outdata, frames, times, status):
        primary_callback(indata, outdata, frames, times, status)
        fifo.push(outdata[:, 0])

    def play_output(outdata, frames, _times, _status):
        outdata[:] = (fifo.pop(frames) * .6)[:, None]

    options = sd.WasapiSettings(auto_convert=True) if host == "Windows WASAPI" else None
    monitor = sd.OutputStream(
        device=device["index"], channels=min(2, device["max_output_channels"]),
        samplerate=rate, dtype="float32", latency="low", callback=play_output,
        extra_settings=options,
    )
    try:
        monitor.start()
    except Exception:
        monitor.close()
        raise
    return monitor, copy_output


def run_stream():
    import sounddevice as sd

    first = json.loads(sys.stdin.readline())
    host = next(i for i, api in enumerate(sd.query_hostapis()) if api["name"] == first["host"])
    devices = sd.query_devices()
    for field, kind in (("mic", "input"), ("output", "output")):
        if not any(device["hostapi"] == host and device["name"] == first[field]
                   and device[f"max_{kind}_channels"] for device in devices):
            raise RuntimeError(f"The selected {kind} device is unavailable to Seed-VC.")
    monitor_name = first.get("monitor")
    monitor_device = None
    if monitor_name and monitor_name != first["output"]:
        monitor_device = next((device for device in devices if device["hostapi"] == host
                               and device["name"] == monitor_name and device["max_output_channels"]), None)
        if monitor_device is None:
            raise RuntimeError("The selected headphone or speaker output is unavailable.")

    local_only = (RUNTIME / "offline-voice-pack").is_file()
    path = reference(first["hero"], local_only=local_only)
    if MODEL_READY.is_file():
        report("loading", "Loading the Seed-VC model from disk (offline).")
    else:
        report("loading", "Preparing Seed-VC. Missing weights will be downloaded.")
    engine = load_engine()
    cpu = engine.device.type == "cpu"
    engine.set_config(
        reference_audio_path=str(path), sg_hostapi=first["host"],
        sg_input_device=first["mic"], sg_output_device=first["output"],
        sr_type="sr_device", block_time=.64 if cpu else .32,
        extra_time_ce=1.5, extra_time=.36, extra_time_right=.08,
        diffusion_steps=4 if cpu else 6, max_prompt_length=3,
    )
    last_report = monotonic()

    def report_speed(inference, _delay, estimate):
        nonlocal last_report
        now = monotonic()
        if inference and now - last_report >= 4:
            last_report = now
            if inference > engine.config.block_time:
                report("running", "Neural audio can't keep up live. Stop live audio and use Record & play.")
            else:
                report("running", f"Neural voice active · estimated delay {estimate:.2f}s")

    engine.on_perf_update = report_speed
    monitor_stream = None
    try:
        if monitor_device:
            # Seed-VC sizes its buffers in start_stream, so use the selected mic's native rate.
            mic_device = next(device for device in devices if device["hostapi"] == host
                              and device["name"] == first["mic"] and device["max_input_channels"])
            engine.set_config(samplerate=int(mic_device["default_samplerate"]))
            monitor_stream, engine._audio_callback = start_monitor(engine, sd, monitor_device, first["host"])
        engine.start_stream()
        report("running", f"Neural voice active ({engine.device.type.upper()}).")
        for line in sys.stdin:
            try:
                path = reference(json.loads(line)["hero"], local_only=local_only)
                engine.set_config(reference_audio_path=str(path))
                report("running", "Neural voice active. Hero reference updated.")
            except (OSError, ValueError) as error:
                raise RuntimeError(f"Could not switch hero: {error}") from error
    finally:
        try:
            engine.stop_stream()
        finally:
            if monitor_stream:
                monitor_stream.close()


def render_recording(hero_id, input_path, output_path):
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from math import gcd

    audio, input_rate = sf.read(input_path, dtype="float32")
    divisor = gcd(input_rate, 16000)
    audio = resample_poly(audio, 16000 // divisor, input_rate // divisor)
    path = reference(hero_id, local_only=(RUNTIME / "offline-voice-pack").is_file())
    engine = load_engine()
    engine.set_config(reference_audio_path=str(path), sr_type="sr_model", block_time=.96,
                      extra_time_ce=1.5, extra_time=.40, extra_time_right=.12,
                      crossfade_time=.06, diffusion_steps=8, max_prompt_length=3)
    # Buffer preparation can use a fixed mono format for file conversion.
    engine.get_device_channels = lambda: 1
    engine._prepare_buffers()
    context = engine.skip_head * 320
    window_size = engine.input_wav_res.numel()
    step = engine.block_frame_16k
    rate = engine.config.samplerate
    output_step = engine.block_frame
    overlap = engine.sola_buffer_frame
    fade = np.linspace(0, 1, overlap, dtype=np.float32)
    padded = np.pad(audio, (context, window_size))
    result = np.zeros(((len(audio) + step - 1) // step) * output_step + overlap, dtype=np.float32)
    for offset in range(0, len(audio), step):
        frame = torch.from_numpy(padded[offset:offset + window_size]).to(engine.device)
        rendered = engine._custom_infer(frame).float().cpu().numpy()
        length = output_step + overlap
        if len(rendered) < length:
            rendered = np.pad(rendered, (0, length - len(rendered)))
        start = (offset // step) * output_step
        if start:
            result[start:start + overlap] *= 1 - fade
            result[start:start + overlap] += rendered[:overlap] * fade
        else:
            result[:overlap] = rendered[:overlap]
        result[start + overlap:start + length] = rendered[overlap:length]
    if not np.isfinite(result).all():
        raise RuntimeError("The neural model produced invalid audio.")
    sf.write(output_path, np.clip(result[:round(len(audio) * rate / 16000)], -1, 1), rate)


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--render"]:
            render_recording(*sys.argv[2:])
        else:
            run_stream()
    except Exception as exc:
        report("fatal", str(exc))
        raise
