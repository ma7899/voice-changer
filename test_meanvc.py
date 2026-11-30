"""MeanVC2 runtime and worker tests (run in the MeanVC2 environment; skipped if not installed).

    .neural\\meanvc2\\venv\\Scripts\\python.exe -m unittest test_meanvc -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:
    import torch

    import meanvc_runtime as mr
    from meanvc_worker import load_embedding, synthetic_speech
    READY = all((mr.CKPTS / f).is_file() for f in ("meanvc2_40ms_40ms.safetensors", "vocos.pt", "fastu2pp_80ms.pt"))
except ImportError:
    READY = False

EMB = (np.random.default_rng(0).standard_normal(256) * 0.5).astype(np.float32)
EMB2 = (np.random.default_rng(1).standard_normal(256) * 0.5).astype(np.float32)


def snr(a, b):
    n = min(len(a), len(b))
    return 10 * np.log10(np.sum(a[:n] ** 2) / max(1e-20, np.sum((a[:n] - b[:n]) ** 2)))


@unittest.skipUnless(READY, "MeanVC2 runtime not installed")
class TestRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.speech = synthetic_speech(6.0)

    def _upstream(self, model):
        sys.path.insert(0, str(mr.SRC / "runtime"))
        import run_rt

        spec = mr.MODELS[model]
        run_rt.VOCODER_PATH = str(mr.CKPTS / "vocos.pt")
        run_rt.MODEL_PATHS[model].update(ckpt=str(mr.CKPTS / spec["ckpt"]), config=str(mr.CKPTS / spec["config"]),
                                         asr_ckpt=str(mr.CKPTS / spec["asr"]))
        run_rt.init_speaker_model = lambda *a, **k: None
        run_rt.extract_embedding = lambda *a, **k: torch.from_numpy(EMB).unsqueeze(0)
        return run_rt.VCRunner("unused.wav", model=model)

    def test_content_features_match_upstream_in_steady_state(self):
        """With 160 ms blocks our generalised interpolation equals upstream's fixed 16 frames
        once streaming (upstream stretches the very first chunk; we keep exact timing)."""
        for model in ("40ms", "120ms"):
            up = self._upstream(model)
            ours = mr.StreamingConverter(model, block=2560, backend="torch")
            compared = 0
            with torch.inference_mode():
                for k, i in enumerate(range(0, len(self.speech) - 2559, 2560)):
                    chunk = self.speech[i:i + 2560]
                    a, b = up._encode_chunk(chunk), ours._encode(chunk)
                    if k >= 2 and a is not None and b is not None:
                        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
                        compared += 1
            self.assertGreater(compared, 20, model)

    def test_dit_and_vocoder_match_upstream(self):
        for model in ("40ms", "120ms"):
            up = self._upstream(model)
            ours = mr.StreamingConverter(model, block=2560, backend="torch")
            ours.set_speaker(EMB)
            n = ours.chunk_size + ours.block_size
            torch.manual_seed(5)
            conds = [torch.randn(1, n, 256) for _ in range(8)]
            torch.manual_seed(9)
            ref = [up._decode_mel(up._vc_step(c)) for c in conds]
            ours.generator.manual_seed(9)
            with torch.inference_mode():
                got = [ours._decode(ours._vc_step(c)) for c in conds]
            self.assertGreater(snr(np.concatenate(ref), np.concatenate(got)), 60, model)

    def test_80ms_blocks_keep_timing(self):
        c = mr.StreamingConverter("40ms", block=1280)
        c.set_speaker(EMB)
        y = c.convert(self.speech)
        self.assertTrue(np.isfinite(y).all())
        self.assertAlmostEqual(len(y) / len(self.speech), 1.0, delta=0.03)

    def test_onnx_matches_torch(self):
        out = {}
        for backend in ("torch", "onnx"):
            c = mr.StreamingConverter("40ms", block=1280, backend=backend, seed=3)
            self.assertEqual(c.backend, backend)
            c.set_speaker(EMB)
            out[backend] = c.convert(self.speech)
        self.assertGreater(snr(out["torch"], out["onnx"]), 50)

    def test_deterministic(self):
        c = mr.StreamingConverter("40ms", block=1280, seed=11)
        c.set_speaker(EMB)
        np.testing.assert_array_equal(c.convert(self.speech), c.convert(self.speech))

    def test_speaker_switch_mid_stream_is_smooth(self):
        c = mr.StreamingConverter("40ms", block=1280)
        c.set_speaker(EMB)
        parts = []
        for i in range(0, len(self.speech) - 1279, 1280):
            if i == 1280 * 30:
                c.set_speaker(EMB2)
            parts.append(c.process(self.speech[i:i + 1280]))
        y = np.concatenate(parts)
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(np.abs(np.diff(y)).max(), 1.0, "no hard discontinuity at the switch")

    def test_position_counters_reset_after_long_streams(self):
        """Upstream resets its position counters after ~40 s (DiT) and ~160 s (encoder)."""
        c = mr.StreamingConverter("40ms", block=1280)
        c.set_speaker(EMB)
        for i in range(0, 1280 * 10, 1280):
            c.process(self.speech[i:i + 1280])
        c.asr_offset, c.vc_offset = 3998, 3996
        out = [c.process(self.speech[i:i + 1280]) for i in range(0, 1280 * 20, 1280)]
        y = np.concatenate(out)
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(c.vc_offset, 200)
        self.assertLess(c.asr_offset, 4000)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            mr.StreamingConverter("40ms", block=1000)
        c = mr.StreamingConverter("40ms", block=1280)
        with self.assertRaises(RuntimeError):
            c.process(self.speech[:1280])  # no speaker yet
        with self.assertRaises(ValueError):
            c.set_speaker(np.full(256, np.nan))


@unittest.skipUnless(READY, "MeanVC2 runtime not installed")
class TestWorker(unittest.TestCase):
    def setUp(self):
        import soundfile as sf

        import voice_pack

        self.tmp = Path(tempfile.mkdtemp())
        self.pack = self.tmp / "pack"
        self.pack.mkdir()
        np.save(self.pack / "speaker_meanvc2.npy", EMB)
        voice_pack.write_json(self.pack / "manifest.json", {"name": "Test", "speaker": {"meanvc2": {
            "file": "speaker_meanvc2.npy"}}})
        sf.write(self.tmp / "in.wav", synthetic_speech(3.0), 16000)

    def run_worker(self, *args):
        env = {**os.environ, "PYTHONUTF8": "1"}
        result = subprocess.run([sys.executable, str(HERE / "meanvc_worker.py"), *map(str, args)],
                                capture_output=True, text=True, env=env, timeout=600)
        msgs = [json.loads(line[len("VOICE_MORPH "):]) for line in result.stdout.splitlines()
                if line.startswith("VOICE_MORPH ")]
        return result.returncode, msgs

    def test_render(self):
        import soundfile as sf

        code, msgs = self.run_worker("render", self.pack, self.tmp / "in.wav", self.tmp / "out.wav",
                                     json.dumps({"model": "40ms", "block": 1280, "effects": {"reverb_mix": 0.2}}))
        self.assertEqual(code, 0, msgs)
        y, rate = sf.read(self.tmp / "out.wav")
        self.assertEqual(rate, 16000)
        self.assertAlmostEqual(len(y) / 16000, 3.0, delta=0.15)

    def test_benchmark_reports_measurements(self):
        code, msgs = self.run_worker("benchmark", json.dumps(
            {"seconds": 3, "profiles": [{"name": "Balanced", "model": "40ms", "block": 1280, "steps": 2}]}))
        self.assertEqual(code, 0, msgs)
        final = msgs[-1]
        self.assertEqual(final["state"], "benchmark")
        r = final["results"][0]
        for key in ("rtf", "median", "p95", "p99", "max", "deadline_misses", "est_latency_ms"):
            self.assertIn(key, r)
        self.assertGreater(r["rtf"], 0)

    def test_missing_and_corrupt_embeddings(self):
        (self.pack / "speaker_meanvc2.npy").write_bytes(b"junk")
        with self.assertRaises(Exception):
            load_embedding(str(self.pack))
        (self.pack / "manifest.json").write_text(json.dumps({"name": "x", "speaker": {}}))
        with self.assertRaises(FileNotFoundError):
            load_embedding(str(self.pack))
        code, msgs = self.run_worker("render", self.pack, self.tmp / "in.wav", self.tmp / "out.wav")
        self.assertNotEqual(code, 0)
        self.assertEqual(msgs[-1]["state"], "fatal")


if __name__ == "__main__":
    unittest.main()
