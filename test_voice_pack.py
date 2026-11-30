"""Voice-pack preparation, DSP state, buffers and hybrid profiles (main environment).

    python -m unittest test_voice_pack -v
"""
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import engine
import hero_effects
import voice_pack as vp

SR = vp.SR


def harmonic(f0, seconds, amp=0.2):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))).astype(np.float32)


def speechy(seconds=6.0, seed=0, noise=1e-3):
    """Syllables of harmonic sound separated by pauses, plus a little background noise."""
    rng = np.random.default_rng(seed)
    x = np.zeros(int(seconds * SR), np.float32)
    pos = int(0.3 * SR)
    while pos < len(x) - SR:
        dur = int(rng.uniform(0.5, 1.0) * SR)
        x[pos:pos + dur] = harmonic(rng.uniform(100, 220), dur / SR) * np.hanning(dur)
        pos += dur + int(rng.uniform(0.4, 0.7) * SR)
    return x + noise * rng.standard_normal(len(x)).astype(np.float32)


def wav_bytes(x, rate=SR):
    buf = io.BytesIO()
    sf.write(buf, x, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class TestAnalysis(unittest.TestCase):
    def test_loudness_reference_tones(self):
        t = np.arange(3 * SR) / SR
        # BS.1770: 0 dBFS 1 kHz sine = -3.01 LUFS (K-weighting designed at 48 kHz; <0.5 dB at 16 kHz)
        self.assertAlmostEqual(vp.loudness_lufs(np.sin(2 * np.pi * 1000 * t)), -3.01, delta=0.5)
        self.assertAlmostEqual(vp.loudness_lufs(0.1 * np.sin(2 * np.pi * 1000 * t)), -23.01, delta=0.5)
        self.assertEqual(vp.loudness_lufs(np.zeros(SR)), -70.0)

    def test_normalize_hits_target_and_respects_peak(self):
        y = vp.normalize_loudness(speechy())
        self.assertAlmostEqual(vp.loudness_lufs(y), vp.TARGET_LUFS, delta=1.0)
        self.assertLessEqual(np.abs(y).max(), 0.97 + 1e-6)

    def test_yin_tracks_pitch(self):
        for f in (80, 150, 320, 600):
            f0, _ = vp.yin(harmonic(f, 1.5))
            self.assertAlmostEqual(float(np.nanmedian(f0)), f, delta=f * 0.01)
            self.assertGreater(np.isfinite(f0).mean(), 0.9)

    def test_yin_ignores_noise(self):
        f0, _ = vp.yin(np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1)
        self.assertLess(np.isfinite(f0).mean(), 0.2)

    def test_segments_and_clipping(self):
        x = speechy()
        segs = vp.speech_segments(x)
        self.assertGreaterEqual(len(segs), 3)
        self.assertTrue(all(e > s for s, e in segs))
        self.assertEqual(vp.clipping_ratio(x), 0.0)
        self.assertGreater(vp.clipping_ratio(np.clip(x * 20, -1, 1)), 0.01)

    def test_snr_ignores_digital_silence(self):
        clean = speechy(noise=0.0)
        self.assertEqual(vp.snr_db(clean, vp.speech_segments(clean)), vp.SNR_CAP)
        noisy = speechy(noise=0.02)
        self.assertLess(vp.snr_db(noisy, vp.speech_segments(noisy)), 30)

    def test_reverb_tail_detected(self):
        dry = speechy(noise=0.0)
        ir = np.exp(-np.arange(int(0.5 * SR)) / (0.15 * SR)) * np.random.default_rng(1).standard_normal(int(0.5 * SR))
        wet = np.convolve(dry, ir * 0.05)[:len(dry)].astype(np.float32) + dry
        t_dry = np.median(vp.tail_levels(dry, vp.speech_segments(dry)))
        t_wet = np.median(vp.tail_levels(wet, vp.speech_segments(wet)))
        self.assertGreater(t_wet, t_dry + 10)


class TestPackLifecycle(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp()) / "hero"
        self.clips = [(f"clip{i}.wav", wav_bytes(speechy(seed=i))) for i in range(3)]
        self.base = hero_effects.hybrid_effect("pudge")

    def tearDown(self):
        shutil.rmtree(self.dir.parent, ignore_errors=True)

    def test_prepare_writes_pack_and_is_cached(self):
        m = vp.prepare_audio(self.dir, {"id": "hero", "name": "Hero", "game": "test"}, self.clips, self.base)
        for name in ("manifest.json", "reference.wav", "preview.wav", "effects.json"):
            self.assertTrue((self.dir / name).is_file(), name)
        self.assertGreaterEqual(sum(s["ref_end"] - s["ref_start"] for s in m["segments"]) / SR, vp.MIN_SPEECH_S)
        ref, rate = sf.read(self.dir / "reference.wav")
        self.assertEqual(rate, SR)
        self.assertAlmostEqual(vp.loudness_lufs(ref.astype(np.float32)), vp.TARGET_LUFS, delta=1.5)
        stamp = (self.dir / "manifest.json").stat().st_mtime_ns
        vp.prepare_audio(self.dir, {"id": "hero", "name": "Hero", "game": "test"}, self.clips, self.base)
        self.assertEqual(stamp, (self.dir / "manifest.json").stat().st_mtime_ns, "unchanged sources must not redo work")

    def test_source_change_invalidates(self):
        vp.prepare_audio(self.dir, {"id": "hero"}, self.clips, self.base)
        changed = self.clips[:2] + [("clip2.wav", wav_bytes(speechy(seed=99)))]
        sources = [{"name": n, "sha256": vp.sha256_bytes(d)} for n, d in changed]
        self.assertFalse(vp.is_current(self.dir, sources))

    def test_speaker_embedding_tied_to_reference(self):
        vp.prepare_audio(self.dir, {"id": "hero"}, self.clips, self.base)
        np.save(self.dir / "speaker_meanvc2.npy", np.ones(256, np.float32))
        m = vp.read_json(self.dir / "manifest.json")
        m["speaker"] = {"meanvc2": {"file": "speaker_meanvc2.npy", "model_sha": "abc",
                                    "reference_key": vp.reference_key(self.dir), "consistency": 0.8}}
        vp.write_json(self.dir / "manifest.json", m)
        self.assertTrue(vp.speaker_current(self.dir, "meanvc2", "abc"))
        self.assertFalse(vp.speaker_current(self.dir, "meanvc2", "other-model"))
        self.assertTrue(vp.validate(self.dir)["neural_ready"])
        # a different reference makes the embedding stale
        vp.write_wav(self.dir / "reference.wav", speechy(seed=5))
        self.assertFalse(vp.speaker_current(self.dir, "meanvc2", "abc"))

    def test_corrupt_assets_fail_validation(self):
        vp.prepare_audio(self.dir, {"id": "hero"}, self.clips, self.base)
        (self.dir / "speaker_meanvc2.npy").write_bytes(b"not a numpy file")
        m = vp.read_json(self.dir / "manifest.json")
        m["speaker"] = {"meanvc2": {"file": "speaker_meanvc2.npy", "model_sha": "x", "reference_key": "y"}}
        vp.write_json(self.dir / "manifest.json", m)
        report = vp.validate(self.dir)
        self.assertFalse(report["ok"])
        self.assertFalse(report["neural_ready"])

    def test_corrupt_clip_is_recorded_not_fatal(self):
        clips = self.clips + [("broken.mp3", b"\x00garbage")]
        m = vp.prepare_audio(self.dir, {"id": "hero"}, clips, self.base)
        self.assertIn("error", next(s for s in m["sources"] if s["name"] == "broken.mp3"))

    def test_no_speech_raises(self):
        with self.assertRaises(ValueError):
            vp.prepare_audio(self.dir, {"id": "hero"}, [("silence.wav", wav_bytes(np.zeros(SR * 3, np.float32)))],
                             self.base)

    def test_status_values(self):
        old = vp.ROOT
        try:
            vp.ROOT = self.dir.parent
            self.assertEqual(vp.status("g", "nobody"), "missing")
            vp.prepare_audio(self.dir.parent / "g" / "h", {"id": "h"}, self.clips, self.base)
            self.assertEqual(vp.status("g", "h"), "invalid")  # prepared but not validated yet
            vp.validate(self.dir.parent / "g" / "h")
            self.assertEqual(vp.status("g", "h"), "audio")
        finally:
            vp.ROOT = old


class TestBuffersAndDsp(unittest.TestCase):
    def test_fifo_prime_underrun_overrun(self):
        f = engine.SampleFifo(8000, max_latency=4000, prime=1000)
        f.push(np.ones(500, np.float32))
        self.assertFalse(f.pop(160).any(), "must wait for the prime amount")
        f.push(np.ones(600, np.float32))
        self.assertTrue(f.pop(160).all())
        for _ in range(10):
            f.pop(160)  # drains: underrun
        self.assertEqual(f.take_stats()["underruns"], 1)
        f.push(np.ones(7000, np.float32))  # exceeds max_latency: oldest dropped
        stats = f.take_stats()
        self.assertEqual(stats["overruns"], 1)
        self.assertLessEqual(f.count, 4000)

    def test_fifo_read_exact_is_lossless(self):
        f = engine.SampleFifo(1000, max_latency=900)
        data = np.arange(700, dtype=np.float32)
        out = np.zeros(300, np.float32)
        f.push(data[:400])
        self.assertTrue(f.read_exact(out))
        self.assertFalse(f.read_exact(np.zeros(200, np.float32)))
        f.push(data[400:])
        rest = np.zeros(400, np.float32)
        self.assertTrue(f.read_exact(rest))
        np.testing.assert_array_equal(np.concatenate([out, rest]), data)

    def test_dsp_state_continuity_across_block_sizes(self):
        """Filters/delays keep state across blocks: any block split gives the same output.
        (The noise gate decides per block by design, so the signal keeps it open.)"""
        params = {"low_db": 6, "high_db": -4, "mid_db": 3, "highpass": 120, "lowpass": 5000,
                  "echo_mix": 0.3, "echo_ms": 90, "reverb_mix": 0.2, "drive": 2.0, "gate_db": -90}
        x = speechy(2.0, noise=1e-3)
        a = engine.VoiceChain(SR, params)
        b = engine.VoiceChain(SR, params)
        whole = np.concatenate([a.process(x[i:i + 160]) for i in range(0, len(x), 160)])
        sizes = np.random.default_rng(3).integers(17, 700, 200)
        parts, pos = [], 0
        for n in sizes:
            parts.append(b.process(x[pos:pos + n]))
            pos += n
            if pos >= len(x):
                break
        parts.append(b.process(x[pos:]))
        np.testing.assert_allclose(whole, np.concatenate(parts)[:len(whole)], atol=1e-6)

    def test_hybrid_profile_rules(self):
        classic = hero_effects._HERO_PARAMS["pudge"]
        hybrid = hero_effects.hybrid_effect("pudge")
        self.assertNotIn("pitch", hybrid, "the neural model already sets the pitch")
        self.assertLess(hybrid["sub_mix"], classic["sub_mix"])
        self.assertLess(hybrid["drive"], classic["drive"])
        off = hero_effects.scale_effects(hybrid, 0.0)
        self.assertEqual(off["reverb_mix"], 0.0)
        self.assertEqual(off["drive"], 1.0)
        self.assertEqual(hero_effects.scale_effects(hybrid, 1.0), hybrid)

    def test_every_hero_has_effects(self):
        heroes = json.loads(Path(__file__).with_name("dota_heroes.json").read_text(encoding="utf-8"))
        for hero in heroes:
            p = engine.full_params(hero_effects.hybrid_effect(hero["id"]))
            self.assertTrue(all(np.isfinite(v) for v in p.values()), hero["id"])


if __name__ == "__main__":
    unittest.main()
