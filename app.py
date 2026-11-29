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

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(HERE, "settings.json")
VBCABLE_URL = "https://vb-audio.com/Cable/"

BG = "#16181d"
PANEL = "#1f232b"
FG = "#e6e6e6"
MUTED = "#8b93a1"
ACCENT = "#e0693a"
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
        self.chars = []
        self.current = None  # selected character dict
        self.params = dict(engine.DEFAULTS)
        self.sliders = {}
        self._loading = False

        root.title("Voice Morph - Character Voice Changer")
        root.geometry("1040x720")
        root.minsize(900, 600)
        root.configure(bg=BG)
        self._style()
        self._build()
        self._refresh_chars(select=self.settings.get("character", "Butcher Brute"))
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
        s.configure("Big.TLabel", background=PANEL, foreground=ACCENT, font=("Segoe UI Semibold", 16))
        s.configure("TLabelframe", background=PANEL, bordercolor="#333")
        s.configure("TLabelframe.Label", background=PANEL, foreground=MUTED)
        s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=30,
                    borderwidth=0, font=("Segoe UI", 11))
        s.configure("Treeview.Heading", background=BG, foreground=MUTED, relief="flat")
        s.map("Treeview", background=[("selected", ACCENT)], foreground=[("selected", "white")])
        s.configure("TButton", background="#2d333d", foreground=FG, borderwidth=0, padding=6)
        s.map("TButton", background=[("active", "#3a414d")])
        s.configure("Accent.TButton", background=ACCENT, foreground="white", font=("Segoe UI Semibold", 11),
                    padding=8)
        s.map("Accent.TButton", background=[("active", "#f07d4f")])
        s.configure("TCombobox", fieldbackground=PANEL, background="#2d333d", foreground=FG, arrowcolor=FG)
        s.configure("TCheckbutton", background=PANEL, foreground=FG)
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)

    def _build(self):
        root = self.root
        main = ttk.Frame(root, padding=10)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=2, uniform="c")
        main.columnconfigure(1, weight=3, uniform="c")
        main.rowconfigure(0, weight=1)

        # ---- left: characters
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ttk.Label(left, text="Characters", style="Title.TLabel").pack(anchor="w", pady=(0, 6))
        self.search = tk.StringVar()
        self.search.trace_add("write", lambda *_: self._refresh_chars(select=self.current and self.current["name"]))
        e = tk.Entry(left, textvariable=self.search, bg=PANEL, fg=FG, insertbackground=FG, relief="flat",
                     font=("Segoe UI", 10))
        e.pack(fill="x", pady=(0, 6), ipady=4)
        tree_frame = ttk.Frame(left)
        tree_frame.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(tree_frame, columns=("name", "game"), show="headings", selectmode="browse")
        self.tree.heading("name", text="Name")
        self.tree.heading("game", text="Style")
        self.tree.column("name", width=180)
        self.tree.column("game", width=120)
        sb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        desc = ttk.Frame(left, style="Panel.TFrame", padding=10)
        desc.pack(fill="x", pady=(8, 0))
        self.lbl_name = ttk.Label(desc, text="", style="Big.TLabel")
        self.lbl_name.pack(anchor="w")
        self.lbl_desc = ttk.Label(desc, text="", style="Muted.TLabel", wraplength=360, justify="left")
        self.lbl_desc.pack(anchor="w", pady=(2, 0))

        # ---- right: routing + tweak
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        route = ttk.LabelFrame(right, text=" Audio routing ", padding=10)
        route.grid(row=0, column=0, sticky="ew")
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
        ttk.Checkbutton(row, text="Bypass (normal voice)", variable=self.bypass,
                        command=lambda: self.eng.set_bypass(self.bypass.get())).pack(side="left", padx=12)
        meters = ttk.Frame(row, style="Panel.TFrame")
        meters.pack(side="right")
        self.meter_in = self._meter(meters, "MIC")
        self.meter_out = self._meter(meters, "OUT")

        self.lbl_status = ttk.Label(route, text="", style="Muted.TLabel", wraplength=560, justify="left")
        self.lbl_status.grid(row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.lbl_link = tk.Label(route, text="", fg=ACCENT, bg=PANEL, cursor="hand2", font=("Segoe UI", 10, "underline"))
        self.lbl_link.grid(row=6, column=0, columnspan=2, sticky="w")
        self.lbl_link.bind("<Button-1>", lambda e: webbrowser.open(VBCABLE_URL))

        tweak = ttk.LabelFrame(right, text=" Tweak this voice (changes are live) ", padding=(10, 6))
        tweak.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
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
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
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
        btns.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(btns, text="Save as new character...", command=self._save_as).pack(side="left")
        ttk.Button(btns, text="Revert changes", command=self._revert).pack(side="left", padx=6)
        self.btn_delete = ttk.Button(btns, text="Delete my character", command=self._delete)
        self.btn_delete.pack(side="left")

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
        q = self.search.get().strip().lower() if hasattr(self, "search") else ""
        self.tree.delete(*self.tree.get_children())
        for i, c in enumerate(self.chars):
            if q and q not in c["name"].lower() and q not in c.get("game", "").lower():
                continue
            name = c["name"] if c["builtin"] else "★ " + c["name"]
            self.tree.insert("", "end", iid=str(i), values=(name, c.get("game", "")))
        target = next((str(i) for i, c in enumerate(self.chars) if c["name"] == select), None)
        if target and self.tree.exists(target):
            self.tree.selection_set(target)
            self.tree.see(target)
        elif self.tree.get_children() and not q:
            self.tree.selection_set(self.tree.get_children()[0])

    def _on_select(self, _e=None):
        sel = self.tree.selection()
        if not sel:
            return
        c = self.chars[int(sel[0])]
        self.current = c
        self.lbl_name.configure(text=c["name"])
        self.lbl_desc.configure(text=c.get("desc", ""))
        self.btn_delete.state(["disabled"] if c["builtin"] else ["!disabled"])
        self._apply_params(engine.full_params(c.get("params", {})))

    def _apply_params(self, p):
        # keep the user's mic gain / gate across character switches
        for k in ("input_gain_db", "gate_db"):
            if k in self.params and k not in (self.current or {}).get("params", {}):
                p[k] = self.params[k]
        self.params = p
        self._loading = True
        for k, sc in self.sliders.items():
            sc.set(p[k])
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
        self.cb_mon["values"] = ["(off)"] + [n for _, n in self.outputs]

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
        if self.eng.running:
            self.eng.stop()
            self.btn_start.configure(text="Start")
            self._check_routing()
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

    def _tick(self):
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
                "monitor": self.cb_mon.get(), "character": self.current["name"] if self.current else None}
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except OSError:
            pass

    def _on_close(self):
        self._save_settings()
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
