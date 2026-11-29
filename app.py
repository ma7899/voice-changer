"""Voice Morph - real-time character voice changer that acts as microphone middleware.

Your mic -> Voice Morph -> "CABLE Input" (virtual cable) ... games / Discord record from "CABLE Output".
"""
import json
import os
import tkinter as tk
import webbrowser
from tkinter import messagebox, simpledialog, ttk

import characters
import engine
from catalog import ACCENT, BG, MUTED, PANEL, TEXT as FG, Catalog
from hero_effects import hero_effect
from neural import NeuralVoice
from recording import Recording

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(HERE, "settings.json")
VBCABLE_URL = "https://vb-audio.com/Cable/"
NEURAL_MODE = "Neural (Seed-VC)"
CLASSIC_MODE = "Classic effects"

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
        self.hero_mode = self.settings.get("voice_mode", NEURAL_MODE)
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
        self.voice_mode = ttk.Combobox(desc, state="readonly", width=18,
                                      values=(NEURAL_MODE, CLASSIC_MODE))
        self.voice_mode.set(CLASSIC_MODE)
        self.voice_mode.pack(side="right")
        self.voice_mode.bind("<<ComboboxSelected>>", self._change_voice_mode)
        self.lbl_name = ttk.Label(desc, text="", style="Big.TLabel")
        self.lbl_name.pack(anchor="w")
        self.lbl_desc = ttk.Label(desc, text="", style="Muted.TLabel", wraplength=275, justify="left")
        self.lbl_desc.pack(anchor="w", pady=(2, 0))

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

    def _on_select(self, c):
        if not c.get("hero_id") and self.neural.process:
            self._stop_neural()
        self.current = c
        self.lbl_name.configure(text=c["name"])
        self.lbl_desc.configure(text=c.get("desc", ""))
        self.btn_delete.state(["disabled"] if c["builtin"] else ["!disabled"])
        self._apply_params(engine.full_params(c.get("params", {})))
        self._update_mode_controls()

    def _on_hero(self, hero):
        if (self.current or {}).get("hero_id") != hero["id"]:
            self._on_select(hero_effect(hero))
            if self.neural.process:
                try:
                    self.neural.select(hero["id"])
                    self.lbl_status.configure(text="Switching neural hero reference…")
                except OSError:
                    self._stop_neural()
                    self.lbl_status.configure(text="Seed-VC stopped while switching heroes. See .neural/seed-vc.log.")
            elif self.eng.running and self._uses_neural():
                self.eng.stop()
                self._start_neural()

    def _uses_neural(self):
        return bool((self.current or {}).get("hero_id")) and self.hero_mode == NEURAL_MODE

    def _change_voice_mode(self, _event=None):
        mode = self.voice_mode.get()
        if mode == self.hero_mode:
            return
        self.hero_mode = mode
        if self.neural.process or self.eng.running:
            self._toggle()
            self._toggle()
        self._update_mode_controls()

    def _update_mode_controls(self):
        hero = bool((self.current or {}).get("hero_id"))
        self.voice_mode.configure(state="readonly" if hero else "disabled")
        self.voice_mode.set(self.hero_mode if hero else CLASSIC_MODE)
        self.lbl_desc.configure(text="Dota 2 · Neural voice conversion" if self._uses_neural()
                                else (self.current or {}).get("desc", ""))
        self.bypass_check.state(["disabled"] if self._uses_neural() else ["!disabled"])
        for slider in self.sliders.values():
            slider.configure(state="disabled" if self._uses_neural() else "normal")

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
            if self._uses_neural():
                sc.configure(state="disabled")
        self._loading = False
        self.eng.set_params(p)

    def _on_slider(self, key, value):
        if self._loading:
            return
        self.params[key] = float(value)
        self.eng.set_params(self.params)

    def _revert(self):
        if self.current:
            self._apply_params(engine.full_params(self.current.get("params", {})))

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
        if self._uses_neural():
            self._start_neural()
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
        self.lbl_status.configure(text="Running - talk into your mic. Your game should use 'CABLE Output' as its microphone.")
        self._save_settings()

    def _start_neural(self):
        try:
            if not self.cb_in.get() or not self.cb_out.get():
                raise RuntimeError("Choose a microphone and output device first.")
            monitor = self.cb_mon.get()
            self.neural.start(self.current["hero_id"], self.cb_api.get(),
                              self.cb_in.get(), self.cb_out.get(),
                              None if monitor == "(off)" else monitor)
        except (OSError, RuntimeError) as error:
            self.btn_start.configure(text="Start")
            self.lbl_status.configure(text=str(error))
            return
        self.btn_start.configure(text="Stop")
        self.lbl_status.configure(text="Preparing neural voice conversion…")
        self._save_settings()

    def _stop_neural(self):
        self.neural.stop()
        self.btn_start.configure(text="Start")
        self._check_routing()

    def _tick(self):
        self.recording.tick()
        for message in self.neural.poll():
            self.lbl_status.configure(text=message["detail"])
        if not self.neural.process and not self.eng.running and self.btn_start.cget("text") == "Stop":
            self.btn_start.configure(text="Start")
        for (c, bar), lvl in ((self.meter_in, self.eng.in_level), (self.meter_out, self.eng.out_level)):
            w = int(110 * min(1.0, lvl))
            c.coords(bar, 0, 0, w, 12)
            c.itemconfigure(bar, fill="#e5534b" if lvl > 0.95 else GOOD)
        if self.eng.error:
            self.lbl_status.configure(text=f"Audio error: {self.eng.error}")
            self.eng.error = None
        self.root.after(50, self._tick)

    def _save_settings(self):
        data = {"hostapi": self.cb_api.get(), "input": self.cb_in.get(), "output": self.cb_out.get(),
                "monitor": self.cb_mon.get(), "character": self.current["name"] if self.current else None,
                "hero_id": (self.current or {}).get("hero_id"), "voice_mode": self.hero_mode}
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
