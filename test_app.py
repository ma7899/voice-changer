"""Engine selection, fallback and settings behaviour of the desktop app (main environment).

    python -m unittest test_app -v
Audio devices and worker processes are stubbed, so this runs on any machine with Tk.
"""
import json
import tkinter as tk
import unittest
from unittest import mock

import app
import hardware


class FakeNeural:
    def __init__(self):
        self.process = None
        self.engine = None
        self.sent = []
        self.started = []

    def start(self, hero, host, mic, output, monitor=None, engine="seedvc", options=None):
        self.process, self.engine = object(), engine
        self.started.append((engine, str(hero), options))

    def send(self, **msg):
        self.sent.append(msg)

    def select(self, hero):
        self.sent.append({"pack" if self.engine == "meanvc2" else "hero": str(hero)})

    def poll(self):
        return iter(())

    def stop(self):
        self.process = None


class AppTest(unittest.TestCase):
    def setUp(self):
        self.patches = [mock.patch.object(app, "load_settings", return_value={"voice_mode": "Auto"}),
                        mock.patch.object(app.neural, "meanvc_ready", return_value=True),
                        mock.patch.object(hardware.neural, "meanvc_ready", return_value=True),
                        mock.patch.object(app.voice_pack, "status", return_value="neural"),
                        mock.patch.object(app.hardware, "load", return_value=None)]
        for p in self.patches:
            p.start()
        self.root = tk.Tk()
        self.root.withdraw()
        self.a = app.App(self.root)
        self.a.neural = FakeNeural()
        self.a._save_settings = lambda: None
        self.a._dev_index = lambda devices, name: 0  # no real audio devices in tests
        self.a.cb_in.set("Mic")
        self.a.cb_out.set("CABLE Input")
        self.heroes = {h["id"]: h for h in self.a.catalog.heroes}

    def tearDown(self):
        self.a.catalog.close()
        self.root.destroy()
        for p in self.patches:
            p.stop()

    def test_auto_without_benchmark_uses_balanced(self):
        self.a._on_hero(self.heroes["pudge"])
        plan = self.a._plan()
        self.assertEqual((plan["engine"], plan["profile"]), ("meanvc2", "Balanced"))
        self.assertEqual(self.a.params["pitch"], 0.0, "post-neural effects never pitch-shift")

    def test_auto_follows_benchmark(self):
        report = {"sustainable": {"Balanced": False, "Low Latency": True, "Maximum Quality": False}}
        self.assertEqual(hardware.recommend(report), "Low Latency")
        report["sustainable"]["Low Latency"] = False
        self.assertEqual(hardware.recommend(report), "Ultra Performance")

    def test_unprepared_hero_or_missing_engine_uses_classic_with_reason(self):
        with mock.patch.object(app.voice_pack, "status", return_value="missing"):
            self.a._on_hero(self.heroes["lion"])
            plan = self.a._plan()
            self.assertEqual(plan["engine"], "classic")
            self.assertIn("Prepare voice", plan["reason"])
        with mock.patch.object(app.neural, "meanvc_ready", return_value=False):
            self.assertIn("setup_meanvc2", self.a._plan()["reason"])

    def test_presets_are_always_classic(self):
        self.a._on_select(self.a.chars[1])
        self.assertEqual(self.a._plan()["engine"], "classic")

    def test_start_sends_profile_and_effects(self):
        self.a._on_hero(self.heroes["axe"])
        self.a._toggle()
        engine, pack, options = self.a.neural.started[-1]
        self.assertEqual(engine, "meanvc2")
        self.assertTrue(pack.endswith("axe"))
        self.assertEqual((options["model"], options["block"], options["steps"]), ("40ms", 1280, 2))
        self.assertNotIn("pitch", {k for k, v in options["effects"].items() if v})

    def test_switching_hero_while_live_swaps_speaker_without_restart(self):
        self.a._on_hero(self.heroes["axe"])
        self.a._toggle()
        starts = len(self.a.neural.started)
        self.a._on_hero(self.heroes["pudge"])
        self.assertEqual(len(self.a.neural.started), starts, "no restart for a speaker switch")
        self.assertTrue(any(str(m.get("pack", "")).endswith("pudge") for m in self.a.neural.sent))

    def test_overload_falls_back_to_classic(self):
        self.a._on_hero(self.heroes["pudge"])
        self.a._toggle()
        with mock.patch.object(self.a.eng, "start") as start:
            self.a._handle_neural({"state": "overload", "detail": "Too slow."})
            start.assert_called_once()
        self.assertIsNone(self.a.neural.process)
        self.assertEqual(self.a._plan()["engine"], "classic")
        self.assertIn("Switched to classic", self.a.lbl_status.cget("text"))
        # choosing a mode again retries neural
        self.a.eng.running = False
        self.a.voice_mode.set("Low Latency (MeanVC2)")
        self.a._change_voice_mode()
        self.assertEqual(self.a._plan()["engine"], "meanvc2")

    def test_worker_crash_falls_back(self):
        self.a._on_hero(self.heroes["pudge"])
        self.a._toggle()
        with mock.patch.object(self.a.eng, "start"):
            self.a._handle_neural({"state": "fatal", "detail": "An audio device stopped (disconnected?)."})
        self.assertEqual(self.a._plan()["engine"], "classic")

    def test_stats_drive_performance_text(self):
        self.a._on_hero(self.heroes["pudge"])
        self.a._toggle()
        self.a._handle_neural({"state": "stats", "stats": {"rtf": 0.45, "block_ms": 80, "median": 36, "p99": 45,
                                                           "latency_ms": 260, "underruns": 0, "cpu_percent": 40,
                                                           "rss_mb": 800}})
        text = self.a._perf_text()
        self.assertIn("RTF 0.45", text)
        self.assertIn("RAM 800 MB", text)

    def test_legacy_settings_migrate(self):
        self.assertEqual(app.LEGACY_MODES["Neural (Seed-VC)"], "Seed-VC (GPU / high-end)")
        with mock.patch.object(app, "load_settings", return_value={"voice_mode": "Classic effects"}):
            root = tk.Tk()
            root.withdraw()
            try:
                b = app.App(root)
                self.assertEqual(b.hero_mode, "Ultra Performance (classic)")
                b.catalog.close()
            finally:
                root.destroy()

    def test_benchmark_sustainability_rule(self):
        ok = {"deadline_misses": 0, "p99": 40, "block_ms": 80, "rtf": 0.45}
        self.assertTrue(hardware.sustainable(ok))
        self.assertFalse(hardware.sustainable({**ok, "p99": 70}))
        self.assertFalse(hardware.sustainable({**ok, "deadline_misses": 1}))
        self.assertFalse(hardware.sustainable({**ok, "rtf": 0.7}))
        json.dumps(hardware.PROFILES)


if __name__ == "__main__":
    unittest.main()
