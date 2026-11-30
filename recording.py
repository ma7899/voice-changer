"""Record a short take and audition its processed output locally."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from tkinter import ttk

import numpy as np
from scipy.signal import resample_poly
import sounddevice as sd
import soundfile as sf

from engine import VoiceChain
import json

import neural
from neural import HERE, PYTHON, RUNTIME, SOURCE, worker_env

MAX_SECONDS = 8


def render_classic(audio, rate, params, bypass):
    chain = VoiceChain(rate, params)
    chain.bypass = bypass
    block = rate // 100
    return np.concatenate([chain.process(audio[i:i + block])
                           for i in range(0, len(audio), block)]).astype(np.float32)


class Recording(ttk.LabelFrame):
    def __init__(self, parent, app):
        super().__init__(parent, text=" Record & play ", padding=8)
        self.app = app
        self.stream = self.playback = self.job = self.process = self.temp = None
        self.result = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.record = ttk.Button(self, text="Record", command=self.toggle_record)
        self.record.pack(side="left")
        self.play = ttk.Button(self, text="Play recording", command=self.toggle_play, state="disabled")
        self.play.pack(side="left", padx=8)
        self.play_raw = ttk.Button(self, text="Play my take", command=lambda: self.toggle_play(raw=True),
                                   state="disabled")
        self.play_raw.pack(side="left")
        self.raw = None
        self.status = ttk.Label(self, text=f"Up to {MAX_SECONDS}s", style="Muted.TLabel", wraplength=145)
        self.status.pack(side="left", fill="x", expand=True)

    def toggle_record(self):
        if self.stream:
            self.finish_record()
            return
        if self.app.eng.running or self.app.neural.process:
            self.status.configure(text="Stop live audio first.")
            return
        device = self.app._dev_index(self.app.inputs, self.app.cb_in.get())
        if device is None:
            self.status.configure(text="Choose a microphone.")
            return
        self.stop_playback()
        self.rate = round(sd.query_devices(device, "input")["default_samplerate"])
        self.take = np.empty(self.rate * MAX_SECONDS, dtype=np.float32)
        self.length = 0
        self.plan = self.app._plan()
        self.hero = self.app.current["hero_id"] if self.plan["engine"] == "seedvc" else None
        self.params = dict(self.app.params)
        self.bypass = self.app.bypass.get()
        try:
            self.stream = sd.InputStream(device=device, channels=1, samplerate=self.rate,
                                         dtype="float32", callback=self.capture)
            self.stream.start()
        except (OSError, sd.PortAudioError):
            if self.stream:
                self.stream.close()
                self.stream = None
            self.status.configure(text="Couldn't open the microphone.")
            return
        self.result = None
        self.play.state(["disabled"])
        self.play_raw.state(["disabled"])
        self.record.configure(text="Stop recording")
        self.status.configure(text="Recording…")

    def capture(self, indata, frames, _time, _status):
        count = min(frames, len(self.take) - self.length)
        self.take[self.length:self.length + count] = indata[:count, 0]
        self.length += count

    def finish_record(self):
        stream, self.stream = self.stream, None
        stream.close()
        self.record.configure(text="Record")
        if not self.length:
            self.status.configure(text="No audio captured.")
            return
        self.record.state(["disabled"])
        self.status.configure(text="Processing recording…")
        audio = self.take[:self.length].copy()
        self.raw = (audio, self.rate)
        self.play_raw.state(["!disabled"])
        if self.plan["engine"] == "meanvc2":
            self.start_meanvc(audio)
            return
        if not self.hero:
            self.job = self.pool.submit(render_classic, audio, self.rate, self.params, self.bypass)
            return
        if not PYTHON.is_file() or not SOURCE.is_dir():
            self.finish_processing(error="Set up Seed-VC first.")
            return
        try:
            self.temp = TemporaryDirectory(prefix="voice-morph-", dir=RUNTIME)
            folder = Path(self.temp.name)
            sf.write(folder / "input.wav", audio, self.rate, subtype="FLOAT")
            with (folder / "render.log").open("wb") as log:
                self.process = subprocess.Popen(
                    [str(PYTHON), "-X", "faulthandler", str(HERE / "seed_worker.py"),
                     "--render", self.hero, str(folder / "input.wav"), str(folder / "output.wav")],
                    cwd=SOURCE, env=worker_env(), stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except (OSError, RuntimeError):
            self.finish_processing(error="Couldn't start Seed-VC.")

    def start_meanvc(self, audio):
        """Convert the take with the same MeanVC2 profile and effects as live mode."""
        cfg = self.plan["config"]
        options = {"model": cfg["model"], "block": cfg["block"], "steps": cfg["steps"],
                   "backend": self.app.advanced["backend"], "effects": self.params}
        try:
            RUNTIME.mkdir(parents=True, exist_ok=True)
            self.temp = TemporaryDirectory(prefix="voice-morph-", dir=RUNTIME)
            folder = Path(self.temp.name)
            sf.write(folder / "input.wav", audio, self.rate, subtype="FLOAT")
            with (folder / "render.log").open("wb") as log:
                self.process = subprocess.Popen(
                    neural.meanvc_command("render", self.app._pack_dir(), folder / "input.wav",
                                          folder / "output.wav", json.dumps(options)),
                    cwd=HERE, env=worker_env(), stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, RuntimeError):
            self.finish_processing(error="Couldn't start MeanVC2.")

    def finish_processing(self, result=None, error=None):
        self.job = self.process = None
        if self.temp:
            self.temp.cleanup()
            self.temp = None
        self.result = result
        self.status.configure(text=error or "Ready to play")
        self.record.state(["!disabled"])
        self.play.state(["disabled"] if error else ["!disabled"])

    def tick(self):
        if self.stream and self.length >= len(self.take):
            self.finish_record()
        if self.job and self.job.done():
            try:
                self.finish_processing((self.job.result(), self.rate))
            except Exception:
                self.finish_processing(error="Couldn't process the recording.")
        if self.process and self.process.poll() is not None:
            try:
                folder = Path(self.temp.name)
                if self.process.returncode:
                    (RUNTIME / "recording.log").write_bytes((folder / "render.log").read_bytes())
                    raise RuntimeError("Neural conversion failed")
                self.finish_processing(sf.read(folder / "output.wav", dtype="float32"))
            except (OSError, RuntimeError):
                self.finish_processing(error="Neural conversion failed. See recording.log.")
        if self.playback and (sd.get_stream() is not self.playback or not self.playback.active):
            self.stop_playback()
            self.status.configure(text="Ready to play")

    def toggle_play(self, raw=False):
        if self.playback:
            self.stop_playback()
            self.status.configure(text="Ready to play")
            return
        device = self.app._preview_device()
        if device is None:
            self.status.configure(text="Choose headphones or speakers.")
            return
        audio, rate = self.raw if raw else self.result
        self.app.catalog.stop_sample()
        try:
            output_rate = round(sd.query_devices(device, "output")["default_samplerate"])
            if rate != output_rate:
                audio = resample_poly(audio, output_rate, rate)
            sd.play(audio, output_rate, device=device)
            self.playback = sd.get_stream()
            self.play.configure(text="Stop playback")
            self.status.configure(text="Playing…")
        except (OSError, sd.PortAudioError):
            self.status.configure(text="Couldn't play the recording.")

    def stop_playback(self):
        if self.playback and sd.get_stream() is self.playback:
            sd.stop()
        self.playback = None
        self.play.configure(text="Play recording")

    def close(self):
        self.stop_playback()
        if self.stream:
            self.stream.close()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        if self.temp:
            self.temp.cleanup()
        self.pool.shutdown(wait=False, cancel_futures=True)
