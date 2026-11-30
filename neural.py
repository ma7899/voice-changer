"""Desktop-side controller for the isolated neural worker processes.

Each neural engine lives in its own Python environment and runs as a child
process that owns the audio devices, so a model crash can never freeze the UI:

    seedvc   Seed-VC Realtime   .neural/venv,          seed_worker.py   (high-end / offline quality)
    meanvc2  MeanVC2 (CPU)      .neural/meanvc2/venv,  meanvc_worker.py (default neural engine)
"""

import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
from threading import Thread

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / ".neural"
PYTHON = RUNTIME / "venv" / "Scripts" / "python.exe"
SOURCE = RUNTIME / "seed-vc"
LOG = RUNTIME / "seed-vc.log"
PREFIX = "VOICE_MORPH "

MEANVC_HOME = Path(os.environ.get("VOICE_MORPH_MEANVC2_HOME") or RUNTIME / "meanvc2")
MEANVC_PYTHON = MEANVC_HOME / "venv" / "Scripts" / "python.exe"
MEANVC_LOG = RUNTIME / "meanvc2.log"
MEANVC_REQUIRED = ("meanvc2_40ms_40ms.safetensors", "meanvc2_120ms_40ms.safetensors", "vocos.pt",
                   "fastu2pp_80ms.pt", "fastu2pp_160ms.pt", "config_40ms_40ms.json", "config_120ms_40ms.json")


def worker_env():
    return {**os.environ, "HF_HOME": str(RUNTIME / "huggingface"),
            "MODELSCOPE_CACHE": str(RUNTIME / "modelscope"), "PYTHONUTF8": "1",
            "HF_HUB_DISABLE_XET": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "120",
            "VOICE_MORPH_MEANVC2_HOME": str(MEANVC_HOME)}


def seedvc_ready() -> bool:
    return PYTHON.is_file() and (SOURCE / "realtime_vc_engine.py").is_file()


def meanvc_ready() -> bool:
    ckpts = MEANVC_HOME / "ckpts"
    return MEANVC_PYTHON.is_file() and (MEANVC_HOME / "src" / "runtime" / "src" / "dit.py").is_file() \
        and all((ckpts / name).is_file() for name in MEANVC_REQUIRED)


def meanvc_command(*args):
    return [str(MEANVC_PYTHON), "-X", "faulthandler", "-u", str(HERE / "meanvc_worker.py"), *map(str, args)]


def spawn(cmd, cwd):
    os.makedirs(RUNTIME, exist_ok=True)
    return subprocess.Popen(cmd, cwd=cwd, env=worker_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


class NeuralVoice:
    def __init__(self):
        self.process = None
        self.engine = None
        self.messages = SimpleQueue()
        self.failed = False

    def start(self, hero, host, mic, output, monitor=None, engine="seedvc", options=None):
        """Seed-VC: `hero` is a hero id. MeanVC2: `hero` is a prepared voice-pack directory."""
        if engine == "meanvc2":
            if not meanvc_ready():
                raise RuntimeError("Set up MeanVC2 first using setup_meanvc2.ps1.")
            cmd, cwd, log = meanvc_command("stream"), HERE, MEANVC_LOG
            first = {"pack": str(hero), "host": host, "mic": mic, "output": output, "monitor": monitor,
                     **(options or {})}
        else:
            if not seedvc_ready():
                raise RuntimeError("Set up Seed-VC first using setup_neural.ps1.")
            cmd = [str(PYTHON), "-X", "faulthandler", "-u", str(HERE / "seed_worker.py")]
            cwd, log = SOURCE, LOG
            first = {"hero": hero, "host": host, "mic": mic, "output": output, "monitor": monitor}
        self.process = spawn(cmd, cwd)
        self.engine = engine
        self.failed = False
        self.messages = SimpleQueue()
        Thread(target=self._read, args=(self.process, self.messages, log), daemon=True).start()
        try:
            self.send(**first)
        except OSError:
            self.stop()
            raise

    @staticmethod
    def _read(process, messages, log_path):
        with process.stdout, open(log_path, "w", encoding="utf-8") as log:
            for line in process.stdout:
                if line.startswith(PREFIX):
                    try:
                        messages.put(json.loads(line[len(PREFIX):]))
                    except ValueError:
                        pass
                    if '"state": "stats"' in line:
                        continue  # keep the log readable; stats go to the UI
                log.write(line)
                log.flush()

    def send(self, **message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    # backwards-compatible name used by the app
    _send = send

    def select(self, hero):
        if self.engine == "meanvc2":
            self.send(pack=str(hero))
        else:
            self.send(hero=hero)

    def poll(self):
        while True:
            try:
                message = self.messages.get_nowait()
                if message["state"] == "fatal":
                    self.failed = True
                yield message
            except Empty:
                break
        if self.process and self.process.poll() is not None:
            self.process.stdin.close()
            self.process = None
            if not self.failed:
                log = "meanvc2.log" if self.engine == "meanvc2" else "seed-vc.log"
                yield {"state": "exited", "detail": f"Neural engine stopped. See .neural/{log}."}

    def stop(self):
        process, self.process = self.process, None
        self.messages = SimpleQueue()
        if process:
            if process.poll() is None:
                try:
                    if self.engine != "meanvc2":  # Seed-VC has no stop message
                        raise subprocess.TimeoutExpired("seed", 0)
                    process.stdin.write('{"stop": true}\n')  # lets MeanVC2 close its devices cleanly
                    process.stdin.flush()
                    process.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            try:
                process.stdin.close()
            except OSError:
                pass


def run_worker(args, on_message=None, timeout=None):
    """Run a one-shot MeanVC2 worker command (prepare/render/benchmark); returns its messages."""
    proc = spawn(meanvc_command(*args), HERE)
    proc.stdin.close()
    messages = []
    for line in proc.stdout:
        if line.startswith(PREFIX):
            try:
                msg = json.loads(line[len(PREFIX):])
            except ValueError:
                continue
            messages.append(msg)
            if on_message:
                on_message(msg)
    proc.wait(timeout=timeout)
    if proc.returncode:
        fatal = next((m["detail"] for m in reversed(messages) if m["state"] == "fatal"), None)
        raise RuntimeError(fatal or f"MeanVC2 worker exited with code {proc.returncode}")
    return messages
