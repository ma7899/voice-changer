"""Illustrated library navigation and original Dota 2 voice previews."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
import tkinter as tk
from tkinter import ttk
from urllib.request import urlopen

from PIL import Image, ImageEnhance, ImageOps, ImageTk
import sounddevice as sd
import soundfile as sf

BG = "#101017"
PANEL = "#191924"
TEXT = "#f6f3ff"
MUTED = "#b4aec6"
ACCENT = "#b6a0ff"
BORDER = "#302c42"
HERE = Path(__file__).parent
HERO_CDN = "https://cdn.cloudflare.steamstatic.com/apps/dota2/images/dota_react/heroes/"
GAME_ART = HERE / "artwork" / "dota.jpg"
GAMES_ART = HERE / "artwork" / "games.jpg"
FILMS_ART = HERE / "artwork" / "films.png"
STUDIO_ART = HERE / "artwork" / "studio.png"
SOUND_CDN = "https://huggingface.co/datasets/Sqls1/dota2-sounds/resolve/main/"
ATTRIBUTES = {0: "Strength", 1: "Agility", 2: "Intelligence", 3: "Universal"}
PAGE_SIZE = 9


def media_bytes(url):
    cache = HERE / ".media-cache"
    cache.mkdir(exist_ok=True)
    path = cache / hashlib.sha256(url.encode()).hexdigest()
    if path.exists():
        return path.read_bytes()
    with urlopen(url, timeout=15) as response:
        data = response.read()
    with NamedTemporaryFile(dir=cache, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(path)
    return data


def artwork(source, size):
    if isinstance(source, Path):
        with Image.open(source) as image:
            return ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS)
    with Image.open(io.BytesIO(media_bytes(source))) as image:
        fitted = ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS)
        return ImageEnhance.Brightness(fitted).enhance(0.84)


def voice_sample(path):
    return sf.read(io.BytesIO(media_bytes(SOUND_CDN + path)), dtype="float32", always_2d=True)


class Catalog(ttk.Frame):
    def __init__(self, parent, choose_preset, choose_hero, preview_device):
        super().__init__(parent)
        self.choose_preset = choose_preset
        self.choose_hero = choose_hero
        self.preview_device = preview_device
        self.heroes = json.loads((HERE / "dota_heroes.json").read_text(encoding="utf-8"))
        self.presets = []
        self.path = "library"
        self.page = 0
        self.selected = None
        self.preview = None
        self.pending = None
        self.photos = {}
        self.pool = ThreadPoolExecutor(max_workers=5)

        self.nav = ttk.Frame(self)
        self.nav.pack(fill="x")
        self.breadcrumb = ttk.Label(self.nav, style="CatalogPath.TLabel")
        self.breadcrumb.pack(side="left")
        self.back = ttk.Button(self.nav, text="‹  Back", command=self.go_back)
        self.back.pack(side="right")
        self.title = ttk.Label(self, style="CatalogTitle.TLabel")
        self.title.pack(anchor="w", pady=(12, 0))
        self.subtitle = ttk.Label(self, style="CatalogPath.TLabel")
        self.subtitle.pack(anchor="w", pady=(2, 14))
        self.query = tk.StringVar()
        self.query.trace_add("write", self.search_changed)
        self.search_row = ttk.Frame(self)
        ttk.Label(self.search_row, text="Search", style="CatalogPath.TLabel").pack(side="left", padx=(0, 10))
        self.search = ttk.Entry(self.search_row, textvariable=self.query)
        self.search.pack(side="left", fill="x", expand=True)

        self.footer = ttk.Frame(self, style="Panel.TFrame", padding=12)
        self.footer.pack(side="bottom", fill="x")
        self.selection = ttk.Label(self.footer, style="Panel.TLabel")
        self.selection.pack(side="left")
        self.sample_button = ttk.Button(self.footer, text="Play original", command=self.play_sample)
        self.sample_button.pack(side="right")
        self.audio_status = ttk.Label(self.footer, style="Muted.TLabel")
        self.audio_status.pack(side="right", padx=8)

        self.pages = ttk.Frame(self)
        self.previous = ttk.Button(self.pages, text="‹", width=4, command=lambda: self.change_page(-1))
        self.previous.pack(side="left")
        self.page_label = ttk.Label(self.pages, style="CatalogPath.TLabel")
        self.page_label.pack(side="left", padx=10)
        self.next = ttk.Button(self.pages, text="›", width=4, command=lambda: self.change_page(1))
        self.next.pack(side="left")
        self.grid_area = ttk.Frame(self)
        self.grid_area.pack(fill="both", expand=True)
        for col in range(3):
            self.grid_area.columnconfigure(col, weight=1, uniform="cards")
        self.cards = {}
        self.render()

    def navigate(self, path):
        self.stop_sample()
        self.selected = None
        self.path = path
        self.page = 0
        if self.query.get():
            self.query.set("")
        else:
            self.render()

    def go_back(self):
        self.navigate("games" if self.path == "dota" else "library")

    def search_changed(self, *_):
        self.page = 0
        self.render()

    def change_page(self, step):
        self.page += step
        self.render()

    def render(self):
        for card in self.grid_area.winfo_children():
            card.destroy()
        self.cards.clear()
        self.back.state(["disabled"] if self.path == "library" else ["!disabled"])
        self.search_row.pack_forget()
        self.pages.pack_forget()
        path = self.path
        if path != "dota":
            self.footer.pack_forget()
        if path == "library":
            self.heading("Voice Morph", "Voice library", "Choose a category to explore.")
            self.card(0, "Games", "Explore game characters", GAMES_ART, lambda: self.navigate("games"))
            self.card(1, "Films", "Browse by film", FILMS_ART, lambda: self.navigate("films"))
            self.card(2, "Voice Studio", "Built-in and saved effects", STUDIO_ART, lambda: self.navigate("studio"))
        elif path == "games":
            self.heading("Library  /  Games", "Games", "Choose a game.")
            self.card(0, "Dota 2", f"{len(self.heroes)} heroes", GAME_ART, lambda: self.navigate("dota"))
        elif path == "films":
            self.heading("Library  /  Films", "Films", "There are no films in the library yet.")
        else:
            is_dota = path == "dota"
            if is_dota and not self.footer.winfo_manager():
                self.footer.pack(side="bottom", fill="x", before=self.grid_area)
            self.update_selection()
            self.search_row.pack(fill="x", pady=(0, 10), before=self.grid_area)
            query = self.query.get().strip().casefold()
            source = self.heroes if is_dota else self.presets
            matches = [item for item in source if query in item["name"].casefold()]
            if is_dota:
                self.heading("Library  /  Games  /  Dota 2", "Dota 2 heroes",
                             f"{len(matches)} of {len(source)} heroes · Select one for your live mic")
            else:
                self.heading("Library  /  Voice Studio", "Voice Studio", "Choose an effect for your live microphone.")
            if not matches:
                ttk.Label(self.grid_area, text="No matches found.").grid(sticky="w", pady=20)
                return
            page_count = (len(matches) + PAGE_SIZE - 1) // PAGE_SIZE
            self.page = min(self.page, page_count - 1)
            if page_count > 1:
                self.pages.pack(side="bottom", anchor="w", pady=(8, 8), before=self.grid_area)
                self.page_label.configure(text=f"{self.page + 1} / {page_count}")
                self.previous.state(["!disabled"] if self.page else ["disabled"])
                self.next.state(["!disabled"] if self.page + 1 < page_count else ["disabled"])
            for i, item in enumerate(matches[self.page * PAGE_SIZE:(self.page + 1) * PAGE_SIZE]):
                if is_dota:
                    self.card(i, item["name"], ATTRIBUTES.get(item["attribute"], "Hero"),
                              HERO_CDN + item["id"] + ".png", lambda hero=item: self.select_hero(hero), compact=True)
                else:
                    self.card(i, item["name"], item.get("game", ""), None,
                              lambda preset=item: self.choose_preset(preset), compact=True)

    def heading(self, path, title, subtitle):
        self.breadcrumb.configure(text=path)
        self.title.configure(text=title)
        self.subtitle.configure(text=subtitle)

    def card(self, index, name, detail, url, command, compact=False):
        height = 83 if compact and url else 112
        width = 230
        card = tk.Canvas(self.grid_area, width=1, height=height + 47 if url else 62,
                         bg=PANEL, highlightthickness=1, highlightbackground=BORDER,
                         highlightcolor=ACCENT, cursor="hand2", takefocus=True)
        card.grid(row=index // 3, column=index % 3, sticky="ew", padx=4, pady=4)
        self.cards[name] = card
        if url:
            card.create_rectangle(0, 0, 1200, height, fill="#262137", outline="")
            key = (url, width, height)
            if key in self.photos:
                card.create_image(0, 0, image=self.photos[key], anchor="nw")
            else:
                future = self.pool.submit(artwork, url, (width, height))
                self.after_idle(self.finish_image, card, key, future)
        else:
            height = 8
        card.create_text(11, height + 13, text=name, fill=TEXT, anchor="w",
                         font=("Segoe UI Semibold", 10), tags="title")
        card.create_text(11, height + 31, text=detail, fill=MUTED, anchor="w", font=("Segoe UI", 9))
        card.bind("<Button-1>", lambda _: (card.focus_set(), command()))
        card.bind("<Return>", lambda _: command())
        card.bind("<space>", lambda _: command())
        card.bind("<Enter>", lambda _: card.configure(highlightbackground=ACCENT))
        card.bind("<Leave>", lambda _: self.mark_card(name, card))
        self.mark_card(name, card)

    def finish_image(self, card, key, future):
        if not card.winfo_exists():
            future.cancel()
            return
        if not future.done():
            self.after(75, self.finish_image, card, key, future)
            return
        try:
            photo = self.photos[key] = ImageTk.PhotoImage(future.result())
        except Exception:
            return
        image = card.create_image(0, 0, image=photo, anchor="nw")
        card.tag_lower(image, "title")

    def select_hero(self, hero):
        self.choose_hero(hero)
        if self.selected != hero:
            self.stop_sample()
            self.selected = hero
            self.update_selection()
            for name, card in self.cards.items():
                self.mark_card(name, card)

    def mark_card(self, name, card):
        active = self.selected and self.selected["name"] == name
        card.configure(highlightbackground=ACCENT if active else BORDER)

    def update_selection(self):
        hero = self.selected
        self.selection.configure(text=hero["name"] if hero else "Select a hero")
        self.sample_button.state(["!disabled"] if hero and hero.get("sample") else ["disabled"])
        if hero and not hero.get("sample"):
            self.audio_status.configure(text="Sample unavailable")

    def play_sample(self):
        if self.pending or self.preview:
            self.stop_sample()
            return
        self.sample_button.configure(text="Cancel")
        self.audio_status.configure(text="Loading…")
        self.pending = self.pool.submit(voice_sample, self.selected["sample"])
        self.finish_sample(self.pending)

    def finish_sample(self, future):
        if future is not self.pending:
            return
        if not future.done():
            self.after(75, self.finish_sample, future)
            return
        self.pending = None
        try:
            data, rate = future.result()
            device = self.preview_device()
            if device is None:
                raise RuntimeError("No speaker or headphone output")
            info = sd.query_devices(device, "output")
            output_rate = round(info["default_samplerate"])
            if rate != output_rate:
                from scipy.signal import resample_poly
                data = resample_poly(data, output_rate, rate, axis=0)
            sd.play(data, output_rate, device=device)
            self.preview = sd.get_stream()
        except Exception:
            self.stop_sample()
            self.audio_status.configure(text="Couldn’t play sample")
            return
        self.sample_button.configure(text="Stop")
        self.audio_status.configure(text="Playing")
        self.check_sample()

    def check_sample(self):
        if self.preview and self.preview.active:
            self.after(100, self.check_sample)
        elif self.preview:
            self.stop_sample()

    def stop_sample(self):
        if self.pending:
            self.pending.cancel()
            self.pending = None
        if self.preview:
            sd.stop()
            self.preview = None
        self.sample_button.configure(text="Play original")
        self.audio_status.configure(text="")

    def close(self):
        self.stop_sample()
        self.pool.shutdown(wait=False, cancel_futures=True)
