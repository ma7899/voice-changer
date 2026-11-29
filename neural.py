"""Desktop-side controller for the isolated Seed-VC process."""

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


def worker_env():
    return {**os.environ, "HF_HOME": str(RUNTIME / "huggingface"),
            "MODELSCOPE_CACHE": str(RUNTIME / "modelscope"), "PYTHONUTF8": "1",
            "HF_HUB_DISABLE_XET": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "120"}


class NeuralVoice:
    def __init__(self):
        self.process = None
        self.messages = SimpleQueue()
        self.failed = False

    def start(self, hero, host, mic, output, monitor=None):
        if not PYTHON.is_file() or not (SOURCE / "realtime_vc_engine.py").is_file():
            raise RuntimeError("Set up Seed-VC first using setup_neural.ps1.")
        self.process = subprocess.Popen(
            [str(PYTHON), "-X", "faulthandler", "-u", str(HERE / "seed_worker.py")],
            cwd=SOURCE, env=worker_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.failed = False
        self.messages = SimpleQueue()
        Thread(target=self._read, args=(self.process, self.messages), daemon=True).start()
        try:
            self._send(hero=hero, host=host, mic=mic, output=output, monitor=monitor)
        except OSError:
            self.stop()
            raise

    @staticmethod
    def _read(process, messages):
        with process.stdout, LOG.open("w", encoding="utf-8") as log:
            for line in process.stdout:
                if line.startswith(PREFIX):
                    messages.put(json.loads(line[len(PREFIX):]))
                log.write(line)
                log.flush()

    def _send(self, **message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def select(self, hero):
        self._send(hero=hero)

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
                yield {"state": "exited", "detail": "Seed-VC stopped. See .neural/seed-vc.log."}

    def stop(self):
        process, self.process = self.process, None
        self.messages = SimpleQueue()
        if process:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdin.close()
