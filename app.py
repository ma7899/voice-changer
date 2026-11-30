"""Voice Morph - real-time character voice changer that acts as microphone middleware.

Your mic -> Voice Morph -> "CABLE Input" (virtual cable) ... games / Discord record from "CABLE Output".
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from tkinter import messagebox, simpledialog, ttk

import characters
import engine
import hardware
import neural
import voice_pack
from catalog import ACCENT, BG, MUTED, PANEL, TEXT as FG, Catalog
from hero_effects import hero_effect, hybrid_effect, scale_effects
from neural import NeuralVoice
from recording import Recording

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(HERE, "settings.json")
VBCABLE_URL = "https://vb-audio.com/Cable/"
# label -> hardware profile (None = automatic, "seedvc" = Seed-VC worker)
MODES = {
    "Auto": None,
    "Ultra Performance (classic)": "Ultra Performance",
    "Low Latency (MeanVC2)": "Low Latency",
    "Balanced (MeanVC2)": "Balanced",
    "Maximum Quality (MeanVC2)": "Maximum Quality",
    "Seed-VC (GPU / high-end)": "seedvc",
}
LEGACY_MODES = {"Neural (Seed-VC)": "Seed-VC (GPU / high-end)", "Classic effects": "Ultra Performance (classic)"}
CLASSIC_MODE = "Ultra Performance (classic)"
ADVANCED_DEFAULTS = {"threads": 1, "prebuffer_ms": 60, "idle_skip": True, "backend": "auto", "intensity": 1.0}

GOOD = "#3fb950"


def load_settings():
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.settings = load_settings()
        self.eng = engine.AudioEngine()
        self.neural = NeuralVoice()
        mode = self.settings.get("voice_mode", "Auto")
        mode = LEGACY_MODES.get(mode, mode)
        self.hero_mode = mode if mode in MODES else "Auto"
        self.advanced = {**ADVANCED_DEFAULTS, **self.settings.get("advanced", {})}
        self.neural_stats = {}
        self.neural_blocked = None  # reason, after an automatic fallback to classic
        self.preparing = None       # hero id being prepared in the background
        self.hardware = hardware.load()
        self.ui_queue = queue.SimpleQueue()  # callbacks from worker threads, run on the Tk thread
        self.chars = []
        self.current = None  # selected character dict
        self.params = dict(engine.DEFAULTS)
        self.sliders = {}
        self._loading = False

        root.title("Voice Morph - Character Voice Changer")
        root.geometry("1210x790")
        root.minsize(1100, 745)
        root.configure(bg=BG)
        self._style()
        self._build()
        self._refresh_chars(select=self.settings.get("character", "Butcher Brute"))
        saved_hero = next((hero for hero in self.catalog.heroes
                           if hero["id"] == self.settings.get("hero_id")), None)
        if saved_hero:
            self._on_hero(saved_hero)
        self._init_devices()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()

    # ------------------------------------------------------------------ UI construction
    def _style(self):
        s = ttk.Style()
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, bordercolor="#333",
                    font=("Segoe UI", 10))
        s.configure("TFrame", background=BG)
        s.configure("Panel.TFrame", background=PANEL)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("Panel.TLabel", background=PANEL)
        s.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
        s.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI Semibold", 13))
        s.configure("CatalogTitle.TLabel", background=BG, foreground=FG, font=("Segoe UI Semibold", 29))
        s.configure("CatalogPath.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 10))
        s.configure("Big.TLabel", background=PANEL, foreground=ACCENT, font=("Segoe UI Semibold", 16))
        s.configure("TLabelframe", background=PANEL, bordercolor="#333")
        s.configure("TLabelframe.Label", background=PANEL, foreground=MUTED)
        s.configure("TButton", background="#2a263b", foreground=FG, borderwidth=0, padding=8)
        s.map("TButton", background=[("active", "#3b3256")], foreground=[("disabled", "#8b849d")])
        s.configure("Accent.TButton", background=ACCENT, foreground=BG, font=("Segoe UI Semibold", 11),
                    padding=8)
        s.map("Accent.TButton", background=[("active", "#cbbbff")])
        s.configure("TCombobox", fieldbackground="#252236", background="#302b43",
                    foreground=FG, arrowcolor=FG, selectbackground="#493b6d", selectforeground=FG)
        s.map("TCombobox", fieldbackground=[("disabled", PANEL), ("readonly", "#252236")],
              foreground=[("disabled", MUTED), ("readonly", FG)],
              selectbackground=[("readonly", "#493b6d")], selectforeground=[("readonly", FG)])
        s.configure("TCheckbutton", background=PANEL, foreground=FG)
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#493b6d")
        self.root.option_add("*TCombobox*Listbox.selectForeground", FG)

    def _build(self):
        root = self.root
        main = ttk.Frame(root, padding=20)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3, uniform="c")
        main.columnconfigure(1, weight=2, uniform="c")
        main.rowconfigure(0, weight=1)

        self.catalog = Catalog(main, self._on_select, self._on_hero, self._preview_device)
        self.catalog.grid(row=0, column=0, sticky="nsew", padx=(0, 22))

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(3, weight=1)
        right.columnconfigure(0, weight=1)
        ttk.Label(right, text="Live microphone", style="Title.TLabel").grid(
            row=0, column=0, sticky="w", pady=(3, 10))
        desc = ttk.Frame(right, style="Panel.TFrame", padding=12)
        desc.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        top = ttk.Frame(desc, style="Panel.TFrame")
        top.pack(fill="x")
        self.voice_mode = ttk.Combobox(top, state="readonly", width=25, values=list(MODES))
        self.voice_mode.set(CLASSIC_MODE)
        self.voice_mode.pack(side="right")
        self.voice_mode.bind("<<ComboboxSelected>>", self._change_voice_mode)
        self.lbl_name = ttk.Label(top, text="", style="Big.TLabel")
        self.lbl_name.pack(side="left", anchor="w")
        self.lbl_desc = ttk.Label(desc, text="", style="Muted.TLabel", wraplength=420, justify="left")
        self.lbl_desc.pack(anchor="w", pady=(2, 0))
        neural_row = ttk.Frame(desc, style="Panel.TFrame")
        neural_row.pack(fill="x", pady=(6, 0))
        self.lbl_pack = ttk.Label(neural_row, text="", style="Muted.TLabel")
        self.lbl_pack.pack(side="left")
        ttk.Button(neural_row, text="Advanced…", command=self._open_advanced).pack(side="right")
        self.btn_prepare = ttk.Button(neural_row, text="Prepare voice", command=self._prepare_hero)
        self.btn_prepare.pack(side="right", padx=6)
        self.intensity = tk.Scale(neural_row, from_=0, to=150, resolution=5, orient="horizontal", length=110,
                                  label="Effects %", bg=PANEL, fg=MUTED, troughcolor="#2d333d", bd=0,
                                  highlightthickness=0, font=("Segoe UI", 8), sliderrelief="flat",
                                  command=lambda v: self._on_intensity(v))
        self.intensity.set(int(self.advanced["intensity"] * 100))
        self.intensity.pack(side="right", padx=6)

        route = ttk.LabelFrame(right, text=" Audio routing ", padding=10)
        route.grid(row=2, column=0, sticky="ew")
        route.columnconfigure(1, weight=1)
        self.cb_api = self._combo(route, 0, "Audio driver")
        self.cb_in = self._combo(route, 1, "Your microphone")
        self.cb_out = self._combo(route, 2, "Send voice to")
        self.cb_mon = self._combo(route, 3, "Hear yourself on")
        self.cb_api.bind("<<ComboboxSelected>>", lambda e: self._fill_devices())
        for cb in (self.cb_in, self.cb_out, self.cb_mon):
            cb.bind("<<ComboboxSelected>>", lambda e: self._check_routing())

        row = ttk.Frame(route, style="Panel.TFrame")
        row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.btn_start = ttk.Button(row, text="Start", style="Accent.TButton", command=self._toggle, width=10)
        self.btn_start.pack(side="left")
        self.bypass = tk.BooleanVar(value=False)
        self.bypass_check = ttk.Checkbutton(row, text="Bypass (normal voice)", variable=self.bypass,
                                           command=lambda: self.eng.set_bypass(self.bypass.get()))
        self.bypass_check.pack(side="left", padx=12)
        meters = ttk.Frame(row, style="Panel.TFrame")
        meters.pack(side="right")
        self.meter_in = self._meter(meters, "MIC")
        self.meter_out = self._meter(meters, "OUT")

        self.lbl_status = ttk.Label(route, text="", style="Muted.TLabel", wraplength=365, justify="left")
        self.lbl_status.grid(row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.lbl_link = tk.Label(route, text="", fg=ACCENT, bg=PANEL, cursor="hand2", font=("Segoe UI", 10, "underline"))
        self.lbl_link.grid(row=6, column=0, columnspan=2, sticky="w")
        self.lbl_link.bind("<Button-1>", lambda e: webbrowser.open(VBCABLE_URL))
        self.lbl_perf = ttk.Label(route, text="", style="Muted.TLabel", font=("Consolas", 8), justify="left")
        self.lbl_perf.grid(row=7, column=0, columnspan=2, sticky="w", pady=(4, 0))

        tweak = ttk.LabelFrame(right, text=" Tweak this voice (changes are live) ", padding=(10, 6))
        tweak.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        tweak.rowconfigure(0, weight=1)
        tweak.columnconfigure(0, weight=1)
        canvas = tk.Canvas(tweak, bg=PANEL, highlightthickness=0)
        vsb = ttk.Scrollbar(tweak, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas, style="Panel.TFrame")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        canvas.configure(yscrollcommand=vsb.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        def scroll_controls(event):
            if event.widget == canvas or str(event.widget).startswith(str(inner) + "."):
                canvas.yview_scroll(int(-event.delta / 120), "units")
        canvas.bind_all("<MouseWheel>", scroll_controls)
        inner.columnconfigure(1, weight=1)
        inner.columnconfigure(3, weight=1)
        for i, (key, label, lo, hi, _default, res) in enumerate(engine.PARAMS):
            r, c = divmod(i, 2)
            ttk.Label(inner, text=label, style="Panel.TLabel").grid(row=r, column=c * 2, sticky="w", padx=(0, 6))
            sc = tk.Scale(inner, from_=lo, to=hi, resolution=res, orient="horizontal", bg=PANEL, fg=FG,
                          troughcolor="#2d333d", highlightthickness=0, activebackground=ACCENT, bd=0,
                          sliderrelief="flat", font=("Segoe UI", 8), command=lambda v, k=key: self._on_slider(k, v))
            sc.grid(row=r, column=c * 2 + 1, sticky="ew", padx=(0, 14))
            self.sliders[key] = sc

        btns = ttk.Frame(right)
        btns.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(btns, text="Save as…", command=self._save_as).pack(side="left")
        ttk.Button(btns, text="Revert", command=self._revert).pack(side="left", padx=6)
        self.btn_delete = ttk.Button(btns, text="Delete preset", command=self._delete)
        self.btn_delete.pack(side="left")
        self.recording = Recording(right, self)
        self.recording.grid(row=5, column=0, sticky="ew", pady=(10, 0))

    def _combo(self, parent, row, label):
        ttk.Label(parent, text=label, style="Panel.TLabel").grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)
        cb = ttk.Combobox(parent, state="readonly")
        cb.grid(row=row, column=1, sticky="ew", pady=3)
        return cb

    def _meter(self, parent, label):
        f = ttk.Frame(parent, style="Panel.TFrame")
        f.pack(side="left", padx=4)
        ttk.Label(f, text=label, style="Muted.TLabel", font=("Segoe UI", 8)).pack(side="left", padx=(0, 4))
        c = tk.Canvas(f, width=110, height=12, bg="#2d333d", highlightthickness=0)
        c.pack(side="left")
        bar = c.create_rectangle(0, 0, 0, 12, fill=GOOD, width=0)
        return c, bar

    # ------------------------------------------------------------------ characters
    def _refresh_chars(self, select=None):
        self.chars = characters.all_characters()
        self.catalog.presets = self.chars
        if self.catalog.path == "studio":
            self.catalog.render()
        target = next((c for c in self.chars if c["name"] == select), self.chars[0])
        self._on_select(target)

    # ------------------------------------------------------------------ engine planning
    def _plan(self):
        """Which engine to run for the current selection, and why."""
        hero = (self.current or {}).get("hero_id")
        if not hero:
            return {"engine": "classic", "label": "Classic effects"}
        choice = MODES.get(self.hero_mode)
        if choice == "seedvc":
            return {"engine": "seedvc", "label": "Seed-VC"}
        if choice != "Ultra Performance" and not neural.meanvc_ready():
            return {"engine": "classic", "label": "Classic effects",
                    "reason": "MeanVC2 isn't installed yet (run setup_meanvc2.ps1)."}
        profile = choice or hardware.recommend(self.hardware)
        cfg = hardware.PROFILES[profile]
        if cfg["engine"] == "classic":
            return {"engine": "classic", "label": f"{profile} · classic effects", "profile": profile}
        if self.neural_blocked:
            return {"engine": "classic", "label": "Classic effects", "reason": self.neural_blocked}
        if not neural.meanvc_ready():
            return {"engine": "classic", "label": "Classic effects",
                    "reason": "MeanVC2 isn't installed yet (run setup_meanvc2.ps1)."}
        status = voice_pack.status("dota2", hero)
        if status != "neural":
            return {"engine": "classic", "label": "Classic effects",
                    "reason": "This hero's neural voice isn't prepared yet. Click Prepare voice."}
        return {"engine": "meanvc2", "profile": profile, "config": cfg,
                "label": f"MeanVC2 · {profile}" + (" (auto)" if choice is None else "")}

    def _uses_neural(self):
        return self._plan()["engine"] != "classic"

    def _hybrid_params(self):
        hero = self.current["hero_id"]
        base = voice_pack.hybrid_effects("dota2", hero) or hybrid_effect(hero)
        return scale_effects(base, self.advanced["intensity"])

    def _pack_dir(self):
        return voice_pack.pack_dir("dota2", self.current["hero_id"])

    # ------------------------------------------------------------------ selection
    def _on_select(self, c):
        if not c.get("hero_id") and self.neural.process:
            self._stop_neural()
        self.current = c
        self.lbl_name.configure(text=c["name"])
        self.btn_delete.state(["disabled"] if c["builtin"] else ["!disabled"])
        self._load_params()
        self._update_mode_controls()

    def _load_params(self):
        plan = self._plan()
        if plan["engine"] == "meanvc2":
            self._apply_params(engine.full_params(self._hybrid_params()))
        else:
            self._apply_params(engine.full_params(self.current.get("params", {})))

    def _on_hero(self, hero):
        if (self.current or {}).get("hero_id") == hero["id"]:
            return
        before = self.neural.engine if self.neural.process else ("classic" if self.eng.running else None)
        self._on_select(hero_effect(hero))
        if before is None:
            return
        after = self._plan()
        if before == after["engine"] == "meanvc2" and self.neural.process:
            try:
                self.neural.select(self._pack_dir())
                self.neural.send(effects=self.params)
                self.lbl_status.configure(text=f"Switching to {hero['name']}…")
            except OSError:
                self._fallback("MeanVC2 stopped while switching heroes.")
        elif before == after["engine"] == "seedvc" and self.neural.process:
            try:
                self.neural.select(hero["id"])
                self.lbl_status.configure(text="Switching neural hero reference…")
            except OSError:
                self._stop_neural()
                self.lbl_status.configure(text="Seed-VC stopped while switching heroes. See .neural/seed-vc.log.")
        elif before != after["engine"]:
            self._restart()
            if after.get("reason"):
                self.lbl_status.configure(text=after["reason"] + " Using classic effects for now.")

    def _restart(self):
        if self.neural.process:
            self._stop_neural()
        if self.eng.running:
            self.eng.stop()
        self._toggle()

    def _change_voice_mode(self, _event=None):
        mode = self.voice_mode.get()
        if mode == self.hero_mode:
            return
        self.hero_mode = mode
        self.neural_blocked = None  # an explicit choice retries neural after a fallback
        running = self.neural.process or self.eng.running
        self._load_params()
        self._update_mode_controls()
        if running:
            self._restart()

    def _update_mode_controls(self):
        hero = bool((self.current or {}).get("hero_id"))
        plan = self._plan()
        self.voice_mode.configure(state="readonly" if hero else "disabled")
        self.voice_mode.set(self.hero_mode if hero else CLASSIC_MODE)
        desc = (self.current or {}).get("desc", "")
        if hero:
            desc = f"Dota 2 · {plan['label']}"
            if plan.get("reason"):
                desc += f"\n{plan['reason']}"
        self.lbl_desc.configure(text=desc)
        self.bypass_check.state(["disabled"] if plan["engine"] != "classic" else ["!disabled"])
        for slider in self.sliders.values():  # MeanVC2: sliders shape the post-neural effects
            slider.configure(state="disabled" if plan["engine"] == "seedvc" else "normal")
        self._update_pack_status()

    def _update_pack_status(self):
        hero = (self.current or {}).get("hero_id")
        if not hero:
            self.lbl_pack.configure(text="")
            self.btn_prepare.state(["disabled"])
            return
        if self.preparing:
            text = f"Preparing {self.preparing}…"
        else:
            text = {"neural": "Neural voice ready", "audio": "Audio prepared · neural voice missing",
                    "invalid": "Voice pack failed validation", "missing": "Neural voice not prepared"}[
                voice_pack.status("dota2", hero)]
            if not neural.meanvc_ready():
                text += " · MeanVC2 not installed"
        self.lbl_pack.configure(text=text)
        self.btn_prepare.state(["disabled"] if self.preparing else ["!disabled"])

    def _on_intensity(self, value):
        self.advanced["intensity"] = float(value) / 100
        if self.current and self._plan()["engine"] == "meanvc2":
            self._apply_params(engine.full_params(self._hybrid_params()))

    def _apply_params(self, p):
        # keep the user's mic gain / gate across character switches
        for k in ("input_gain_db", "gate_db"):
            if k in self.params and k not in (self.current or {}).get("params", {}):
                p[k] = self.params[k]
        self.params = p
        self._loading = True
        for k, sc in self.sliders.items():
            sc.configure(state="normal")
            sc.set(p[k])
        self._loading = False
        self._push_params()

    def _push_params(self):
        if self.neural.process and self.neural.engine == "meanvc2":
            try:
                self.neural.send(effects=self.params, gate_db=self.params["gate_db"],
                                 input_gain_db=self.params["input_gain_db"])
            except OSError:
                pass
        else:
            self.eng.set_params(self.params)

    def _on_slider(self, key, value):
        if self._loading:
            return
        self.params[key] = float(value)
        self._push_params()

    def _revert(self):
        if self.current:
            self._load_params()

    def _changed_params(self):
        return {k: v for k, v in self.params.items() if abs(v - engine.DEFAULTS[k]) > 1e-9}

    def _save_as(self):
        base = self.current["name"] if self.current else "My Voice"
        name = simpledialog.askstring("Save character", "Name for this character voice:",
                                      initialvalue=base if self.current and not self.current["builtin"] else f"My {base}",
                                      parent=self.root)
        if not name:
            return
        desc = simpledialog.askstring("Save character", "Short description (optional):",
                                      initialvalue=(self.current or {}).get("desc", ""), parent=self.root) or ""
        user = [c for c in characters.load_user() if c["name"] != name]
        user.append({"name": name, "game": "My voices", "desc": desc, "params": self._changed_params()})
        characters.save_user(user)
        self._refresh_chars(select=name)

    def _delete(self):
        if not self.current or self.current["builtin"]:
            return
        if not messagebox.askyesno("Delete", f"Delete your character '{self.current['name']}'?", parent=self.root):
            return
        characters.save_user([c for c in characters.load_user() if c["name"] != self.current["name"]])
        self._refresh_chars()

    # ------------------------------------------------------------------ devices
    def _init_devices(self):
        apis = engine.list_hostapis()
        self.cb_api["values"] = apis
        want = self.settings.get("hostapi")
        if want not in apis:
            want = "Windows WASAPI" if "Windows WASAPI" in apis else apis[0]
        self.cb_api.set(want)
        self._fill_devices(first=True)

    def _fill_devices(self, first=False):
        api = self.cb_api.get()
        self.inputs = engine.list_devices(api, "input")
        self.outputs = engine.list_devices(api, "output")
        self.cb_in["values"] = [n for _, n in self.inputs]
        self.cb_out["values"] = [n for _, n in self.outputs]
        self.cb_mon["values"] = ["(off)"] + [n for _, n in self.outputs if self._is_playback_device(n)]

        def pick(cb, names, saved, prefer, avoid):
            if first and saved in names:
                cb.set(saved)
                return
            for n in names:
                if prefer and prefer(n):
                    cb.set(n)
                    return
            for n in names:
                if not avoid(n):
                    cb.set(n)
                    return
            if names:
                cb.set(names[0])

        is_cable = lambda n: "cable" in n.lower() or "voicemeeter" in n.lower()
        pick(self.cb_in, list(self.cb_in["values"]), self.settings.get("input"), None, is_cable)
        pick(self.cb_out, list(self.cb_out["values"]), self.settings.get("output"),
             lambda n: "cable input" in n.lower(), lambda n: False)
        mon_names = list(self.cb_mon["values"])
        self.cb_mon.set(self.settings.get("monitor") if first and self.settings.get("monitor") in mon_names else "(off)")
        self._check_routing()

    def _dev_index(self, devices, name):
        return next((i for i, n in devices if n == name), None)

    def _preview_device(self):
        preferred = self._dev_index(self.outputs, self.cb_mon.get())
        if preferred is not None and self._is_playback_device(self.cb_mon.get()):
            return preferred
        return next((i for i, name in self.outputs if self._is_playback_device(name)
                     and any(word in name.casefold() for word in ("speaker", "headphone", "headset"))), None)

    @staticmethod
    def _is_playback_device(name):
        return not any(word in name.casefold() for word in ("cable", "virtual", "voicemeeter"))

    def _check_routing(self):
        has_cable = any("cable" in n.lower() for _, n in self.outputs)
        out = self.cb_out.get().lower()
        msgs = []
        link = ""
        if not has_cable:
            msgs.append("No virtual cable found. Install the free VB-Audio Virtual Cable, restart this app, "
                        "then choose 'CABLE Input' here and 'CABLE Output' as the microphone in your game.")
            link = "Download VB-Audio Virtual Cable"
        elif "cable" not in out:
            msgs.append("Tip: pick 'CABLE Input' under 'Send voice to' so games can use the changed voice.")
        else:
            msgs.append("In your game / Discord / Steam voice settings choose 'CABLE Output' as the microphone.")
        if "cable" in self.cb_in.get().lower():
            msgs.append("Warning: your microphone is set to a virtual cable - pick your real mic to avoid a feedback loop.")
        self.lbl_status.configure(text="\n".join(msgs))
        self.lbl_link.configure(text=link)

    # ------------------------------------------------------------------ run
    def _toggle(self):
        if self.recording.stream or self.recording.process:
            self.recording.status.configure(text="Finish the recording first.")
            return
        if self.neural.process:
            self._stop_neural()
            return
        if self.eng.running:
            self.eng.stop()
            self.btn_start.configure(text="Start")
            self._check_routing()
            return
        plan = self._plan()
        if plan["engine"] != "classic":
            self._start_neural(plan)
            return
        in_dev = self._dev_index(self.inputs, self.cb_in.get())
        out_dev = self._dev_index(self.outputs, self.cb_out.get())
        mon_dev = self._dev_index(self.outputs, self.cb_mon.get())
        if in_dev is None or out_dev is None:
            messagebox.showerror("Voice Morph", "Choose a microphone and an output device first.")
            return
        self.eng.set_params(self.params)
        try:
            self.eng.start(in_dev, out_dev, mon_dev)
        except Exception as e:
            messagebox.showerror("Voice Morph", f"Could not open the audio devices:\n\n{e}\n\n"
                                 "Try another 'Audio driver' (MME is the most compatible).")
            return
        self.eng.set_bypass(self.bypass.get())
        self.btn_start.configure(text="Stop")
        plan = self._plan()
        note = f"{plan['reason']} " if plan.get("reason") else ""
        self.lbl_status.configure(text=note + "Running - talk into your mic. Your game should use "
                                  "'CABLE Output' as its microphone.")
        self._save_settings()

    def _start_neural(self, plan=None):
        plan = plan or self._plan()
        try:
            if not self.cb_in.get() or not self.cb_out.get():
                raise RuntimeError("Choose a microphone and output device first.")
            monitor = self.cb_mon.get()
            monitor = None if monitor == "(off)" else monitor
            if plan["engine"] == "meanvc2":
                cfg = plan["config"]
                adv = self.advanced
                options = {"model": cfg["model"], "block": cfg["block"], "steps": cfg["steps"],
                           "threads": adv["threads"], "backend": adv["backend"],
                           "prebuffer_ms": adv["prebuffer_ms"], "idle_skip": adv["idle_skip"],
                           "effects": self.params, "gate_db": self.params["gate_db"],
                           "input_gain_db": self.params["input_gain_db"]}
                self.neural.start(self._pack_dir(), self.cb_api.get(), self.cb_in.get(), self.cb_out.get(),
                                  monitor, engine="meanvc2", options=options)
            else:
                self.neural.start(self.current["hero_id"], self.cb_api.get(), self.cb_in.get(),
                                  self.cb_out.get(), monitor, engine="seedvc")
        except (OSError, RuntimeError) as error:
            self.btn_start.configure(text="Start")
            self.lbl_status.configure(text=str(error))
            return
        self.neural_stats = {}
        self.btn_start.configure(text="Stop")
        self.lbl_status.configure(text="Preparing neural voice conversion…")
        self._save_settings()

    def _stop_neural(self):
        self.neural.stop()
        self.neural_stats = {}
        self.btn_start.configure(text="Start")
        self._check_routing()

    def _fallback(self, reason):
        """Neural engine failed or can't keep up: continue with classic effects instead of going silent."""
        engine_name = self.neural.engine
        self.neural.stop()
        self.neural_stats = {}
        if engine_name != "meanvc2":
            self.btn_start.configure(text="Start")
            self.lbl_status.configure(text=reason)
            return
        self.neural_blocked = reason
        self._load_params()
        self._update_mode_controls()
        self._toggle()  # starts classic: the plan now returns classic
        self.lbl_status.configure(text=f"{reason} Switched to classic effects. Choose a mode again to retry, "
                                  "or run the benchmark under Advanced.")

    def _handle_neural(self, message):
        state = message.get("state")
        if state == "stats":
            self.neural_stats = message["stats"]
        elif state == "overload":
            self._fallback(message["detail"])
        elif state in ("fatal", "exited") and self.neural.engine == "meanvc2":
            self._fallback(message["detail"])
        elif message.get("detail"):
            self.lbl_status.configure(text=message["detail"])

    def _perf_text(self):
        if self.neural.process and self.neural.engine == "meanvc2" and self.neural_stats:
            s = self.neural_stats
            text = (f"MeanVC2 · RTF {s['rtf']:.2f} · block {s['block_ms']:.0f} ms: median "
                    f"{s.get('median', 0):.0f} / p99 {s.get('p99', 0):.0f} ms · est. latency ~{s['latency_ms']:.0f} ms")
            extra = []
            if "cpu_percent" in s:
                extra.append(f"CPU {s['cpu_percent']:.0f}% of one core")
            if "rss_mb" in s:
                extra.append(f"RAM {s['rss_mb']:.0f} MB")
            extra.append(f"underruns {s['underruns']}")
            return text + "\n" + " · ".join(extra)
        if self.eng.running:
            s = self.eng.stats()
            if s:
                return (f"Classic DSP · {s['median']:.2f} ms per {s['block_ms']:.0f} ms block (p99 {s['p99']:.2f}) · "
                        f"est. latency ~{s['latency_ms']:.0f} ms")
        return ""

    def _tick(self):
        while True:
            try:
                self.ui_queue.get_nowait()()
            except queue.Empty:
                break
        self.recording.tick()
        for message in self.neural.poll():
            self._handle_neural(message)
        if not self.neural.process and not self.eng.running and self.btn_start.cget("text") == "Stop":
            self.btn_start.configure(text="Start")
        if self.neural.process and self.neural_stats:
            levels = (self.neural_stats.get("in_level", 0), self.neural_stats.get("out_level", 0))
        else:
            levels = (self.eng.in_level, self.eng.out_level)
        for (c, bar), lvl in zip((self.meter_in, self.meter_out), levels):
            w = int(110 * min(1.0, lvl))
            c.coords(bar, 0, 0, w, 12)
            c.itemconfigure(bar, fill="#e5534b" if lvl > 0.95 else GOOD)
        self._tick_count = getattr(self, "_tick_count", 0) + 1
        if self._tick_count % 10 == 0:
            self.lbl_perf.configure(text=self._perf_text())
        if self.eng.error:
            self.lbl_status.configure(text=f"Audio error: {self.eng.error}")
            self.eng.error = None
        self.root.after(50, self._tick)

    # ------------------------------------------------------------------ preparation & advanced
    def _prepare_hero(self):
        hero = (self.current or {}).get("hero_id")
        if not hero or self.preparing:
            return
        self.preparing = self.current["name"]
        self._update_pack_status()
        cmd = [sys.executable, os.path.join(HERE, "prepare_voice_pack.py"), "--heroes", hero, "--skip-seed"]

        def work():
            try:
                result = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=1800,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                out = (result.stdout + result.stderr).strip().splitlines()
                message = out[-1] if out else "Done."
            except (OSError, subprocess.TimeoutExpired) as error:
                message = f"Preparation failed: {error}"
            self.ui_queue.put(lambda: self._prepared(hero, message))

        threading.Thread(target=work, daemon=True).start()

    def _prepared(self, hero, message):
        self.preparing = None
        self.lbl_status.configure(text=message)
        if (self.current or {}).get("hero_id") == hero:
            running = self.neural.process or self.eng.running
            self._load_params()
            self._update_mode_controls()
            if running and self._plan()["engine"] != (self.neural.engine if self.neural.process else "classic"):
                self._restart()
        else:
            self._update_pack_status()

    def _open_advanced(self):
        AdvancedDialog(self)

    def _save_settings(self):
        data = {"hostapi": self.cb_api.get(), "input": self.cb_in.get(), "output": self.cb_out.get(),
                "monitor": self.cb_mon.get(), "character": self.current["name"] if self.current else None,
                "hero_id": (self.current or {}).get("hero_id"), "voice_mode": self.hero_mode,
                "advanced": self.advanced}
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except OSError:
            pass

    def _on_close(self):
        self._save_settings()
        self.recording.close()
        self.neural.stop()
        self.catalog.close()
        self.eng.stop()
        self.root.destroy()


def folder_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


class AdvancedDialog(tk.Toplevel):
    """Technical settings, hardware benchmark and cache management (kept out of the main window)."""

    def __init__(self, app):
        super().__init__(app.root, bg=BG)
        self.app = app
        self.title("Voice Morph - Advanced")
        self.geometry("720x620")
        self.transient(app.root)
        adv = app.advanced
        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)

        box = ttk.LabelFrame(body, text=" Neural engine (applies on next Start) ", padding=10)
        box.pack(fill="x")
        self.threads = tk.IntVar(value=adv["threads"])
        self.prebuffer = tk.IntVar(value=adv["prebuffer_ms"])
        self.idle = tk.BooleanVar(value=adv["idle_skip"])
        self.backend = tk.StringVar(value=adv["backend"])
        rows = [("CPU threads", ttk.Spinbox(box, from_=1, to=4, width=6, textvariable=self.threads)),
                ("Safety buffer (ms)", ttk.Spinbox(box, from_=20, to=300, increment=10, width=6,
                                                   textvariable=self.prebuffer)),
                ("Inference backend", ttk.Combobox(box, state="readonly", width=10, textvariable=self.backend,
                                                   values=("auto", "onnx", "torch")))]
        for i, (label, widget) in enumerate(rows):
            ttk.Label(box, text=label, style="Panel.TLabel").grid(row=i, column=0, sticky="w", pady=2)
            widget.grid(row=i, column=1, sticky="w", padx=8)
        ttk.Checkbutton(box, text="Skip the model while you are silent (saves CPU in game)",
                        variable=self.idle).grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(box, text="1 thread is usually fastest: the model is small and extra threads compete with "
                  "the game. A larger safety buffer adds latency but prevents dropouts.",
                  style="Muted.TLabel", wraplength=640).grid(row=4, column=0, columnspan=2, sticky="w", pady=(6, 0))

        bench = ttk.LabelFrame(body, text=" Hardware benchmark ", padding=10)
        bench.pack(fill="both", expand=True, pady=(10, 0))
        top = ttk.Frame(bench, style="Panel.TFrame")
        top.pack(fill="x")
        self.btn_bench = ttk.Button(top, text="Run benchmark (about 1 minute)", command=self.run_benchmark)
        self.btn_bench.pack(side="left")
        self.bench_text = tk.Text(bench, height=10, bg=PANEL, fg=FG, relief="flat", font=("Consolas", 9),
                                  wrap="word")
        self.bench_text.pack(fill="both", expand=True, pady=(8, 0))
        self.show(hardware.describe(app.hardware))

        store = ttk.LabelFrame(body, text=" Voice packs and downloads ", padding=10)
        store.pack(fill="x", pady=(10, 0))
        self.lbl_sizes = ttk.Label(store, text="Measuring…", style="Muted.TLabel")
        self.lbl_sizes.pack(anchor="w")
        row = ttk.Frame(store, style="Panel.TFrame")
        row.pack(fill="x", pady=(6, 0))
        self.btn_all = ttk.Button(row, text="Prepare all heroes", command=self.prepare_all)
        self.btn_all.pack(side="left")
        ttk.Button(row, text="Clear download cache", command=self.clear_cache).pack(side="left", padx=6)
        ttk.Button(row, text="Close", command=self.close).pack(side="right")
        self.protocol("WM_DELETE_WINDOW", self.close)
        threading.Thread(target=self.measure, daemon=True).start()

    def show(self, text):
        self.bench_text.delete("1.0", "end")
        self.bench_text.insert("end", text)

    def measure(self):
        sizes = [(name, folder_size(os.path.join(HERE, path))) for name, path in
                 (("Downloads", ".media-cache"), ("Voice packs", "voice_packs"), ("Neural engines", ".neural"))]
        text = " · ".join(f"{name} {size / 2 ** 20:,.0f} MB" for name, size in sizes)
        self.app.ui_queue.put(lambda: self.winfo_exists() and self.lbl_sizes.configure(text=text))

    def run_benchmark(self):
        if not neural.meanvc_ready():
            self.show("MeanVC2 is not installed. Run setup_meanvc2.ps1 first.")
            return
        if self.app.neural.process or self.app.eng.running:
            self.show("Stop live audio first so the benchmark measures this computer, not the running session.")
            return
        self.btn_bench.state(["disabled"])
        self.show("Benchmarking idle, then with simulated game load…\n")

        def progress(msg):
            if msg["state"] == "benchmark_step":
                r = msg["result"]
                line = f"{r['name']}: RTF {r['rtf']:.2f}, p99 {r['p99']:.0f} ms per {r['block_ms']:.0f} ms block\n"
                self.app.ui_queue.put(lambda: self.winfo_exists() and self.bench_text.insert("end", line))

        def work():
            try:
                report = hardware.run(progress)
                text = hardware.describe(report)
            except Exception as error:
                report, text = None, f"Benchmark failed: {error}"
            self.app.ui_queue.put(lambda: self.benchmark_done(report, text))

        threading.Thread(target=work, daemon=True).start()

    def benchmark_done(self, report, text):
        if report:
            self.app.hardware = report
            self.app.neural_blocked = None
            self.app._update_mode_controls()
        if self.winfo_exists():
            self.btn_bench.state(["!disabled"])
            self.show(text)

    def prepare_all(self):
        self.btn_all.state(["disabled"])
        self.lbl_sizes.configure(text="Preparing every hero (downloads, cleaning, neural voices). "
                                 "This can take 15-30 minutes once…")
        cmd = [sys.executable, os.path.join(HERE, "prepare_voice_pack.py")]

        def work():
            try:
                result = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                lines = (result.stdout + result.stderr).strip().splitlines()
                text = lines[-1] if lines else "Done."
            except OSError as error:
                text = f"Failed: {error}"
            self.app.ui_queue.put(lambda: self.winfo_exists() and (self.lbl_sizes.configure(text=text),
                                                           self.btn_all.state(["!disabled"])))
            self.app.ui_queue.put(self.app._update_mode_controls)

        threading.Thread(target=work, daemon=True).start()

    def clear_cache(self):
        if not messagebox.askyesno("Clear download cache", "Delete downloaded portraits and voice clips? "
                                   "Prepared voice packs are kept; previews download again when needed.",
                                   parent=self):
            return
        shutil.rmtree(os.path.join(HERE, ".media-cache"), ignore_errors=True)
        threading.Thread(target=self.measure, daemon=True).start()

    def close(self):
        try:
            self.app.advanced.update(threads=max(1, min(4, int(self.threads.get()))),
                                     prebuffer_ms=max(20, min(300, int(self.prebuffer.get()))),
                                     idle_skip=bool(self.idle.get()), backend=self.backend.get())
        except (tk.TclError, ValueError):
            pass
        self.app._save_settings()
        self.destroy()


def main():
    try:  # crisp text on high-DPI screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
