"""Built-in character voices plus loading/saving of your own.

Each character only lists the parameters it changes; everything else uses the
defaults from engine.PARAMS. Your own characters are stored in
user_characters.json next to this file and can override built-ins by name.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
USER_FILE = os.path.join(HERE, "user_characters.json")

BUILTIN = [
    {"name": "Your Own Voice", "game": "-", "desc": "No effect, clean pass-through.", "params": {}},
    {"name": "Butcher Brute", "game": "Fantasy MOBA",
     "desc": "Huge, wet, gravelly giant with a chesty sub-voice. Closest to a big hulking butcher-type hero.",
     "params": {"pitch": -5, "sub_pitch": -12, "sub_mix": 0.35, "growl_rate": 26, "growl_depth": 0.22,
                "drive": 2.4, "low_db": 5, "mid_freq": 700, "mid_db": 3, "high_db": -5,
                "lowpass": 6000, "reverb_size": 0.2, "reverb_mix": 0.08, "output_gain_db": -2}},
    {"name": "Demon Lord", "game": "Fantasy / Horror",
     "desc": "Two-layered infernal voice that fills a cathedral.",
     "params": {"pitch": -7, "sub_pitch": -12, "sub_mix": 0.55, "growl_rate": 40, "growl_depth": 0.3,
                "drive": 3.5, "low_db": 6, "high_db": -3, "reverb_size": 0.8, "reverb_mix": 0.3, "output_gain_db": -3}},
    {"name": "Stone Golem", "game": "Fantasy RPG",
     "desc": "Slow, rumbling, rocky and muffled.",
     "params": {"pitch": -10, "growl_rate": 14, "growl_depth": 0.35, "drive": 2.0, "low_db": 6,
                "lowpass": 2600, "reverb_size": 0.4, "reverb_mix": 0.15, "output_gain_db": 0}},
    {"name": "Fire Dragon", "game": "Fantasy RPG",
     "desc": "Roaring beast with a hot, crackling growl.",
     "params": {"pitch": -7, "sub_pitch": -12, "sub_mix": 0.4, "growl_rate": 48, "growl_depth": 0.45,
                "drive": 4.5, "low_db": 4, "mid_freq": 1500, "mid_db": 3, "reverb_size": 0.6, "reverb_mix": 0.22, "output_gain_db": -3}},
    {"name": "Cave Troll", "game": "Fantasy",
     "desc": "Dim-witted, nasal, lumbering brute.",
     "params": {"pitch": -4, "growl_rate": 9, "growl_depth": 0.2, "mid_freq": 900, "mid_db": 6,
                "high_db": -6, "lowpass": 3500, "drive": 1.6}},
    {"name": "Battle Robot", "game": "Sci-fi",
     "desc": "Metallic ring-modulated machine with a tinny resonance.",
     "params": {"ring_freq": 55, "ring_mix": 0.75, "bits": 9, "highpass": 250, "mid_freq": 1600,
                "mid_db": 6, "echo_ms": 22, "echo_feedback": 0.55, "echo_mix": 0.35}},
    {"name": "Radio Commander", "game": "Military shooter",
     "desc": "Compressed squad-radio comms. Over.",
     "params": {"highpass": 450, "lowpass": 3200, "drive": 4.0, "bits": 10, "mid_freq": 1800,
                "mid_db": 5, "output_gain_db": -2}},
    {"name": "Goblin Tinkerer", "game": "Fantasy",
     "desc": "Small, crafty, sharp and a little crunchy.",
     "params": {"pitch": 6, "drive": 1.8, "highpass": 220, "mid_freq": 2200, "mid_db": 4}},
    {"name": "Forest Fairy", "game": "Fantasy",
     "desc": "Tiny sparkling voice with an airy shimmer.",
     "params": {"pitch": 9, "high_pitch": 12, "high_mix": 0.15, "highpass": 350, "high_db": 4,
                "reverb_size": 0.7, "reverb_mix": 0.3}},
    {"name": "Lich King Ghost", "game": "Fantasy / Horror",
     "desc": "Cold undead whisper echoing from the grave.",
     "params": {"pitch": -3, "high_pitch": 12, "high_mix": 0.2, "lowpass": 5000, "high_db": -2,
                "echo_ms": 170, "echo_feedback": 0.4, "echo_mix": 0.3, "reverb_size": 0.9, "reverb_mix": 0.45}},
    {"name": "Arena Announcer", "game": "Esports / Fighting",
     "desc": "Deep, booming stadium voice.",
     "params": {"pitch": -2, "low_db": 4, "mid_freq": 2500, "mid_db": 2, "echo_ms": 260,
                "echo_feedback": 0.3, "echo_mix": 0.22, "reverb_size": 0.75, "reverb_mix": 0.3}},
    {"name": "Chipmunk", "game": "Fun",
     "desc": "Classic squeaky helium voice.",
     "params": {"pitch": 12, "highpass": 200}},
    {"name": "Alien Overlord", "game": "Sci-fi",
     "desc": "Warbling extraterrestrial with a double voice.",
     "params": {"pitch": 3, "sub_pitch": -10, "sub_mix": 0.5, "ring_freq": 180, "ring_mix": 0.35,
                "growl_rate": 7, "growl_depth": 0.3, "reverb_size": 0.5, "reverb_mix": 0.2}},
]


def load_user():
    try:
        with open(USER_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [c for c in data if isinstance(c, dict) and "name" in c]
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_user(chars):
    with open(USER_FILE, "w", encoding="utf-8") as f:
        json.dump(chars, f, indent=2)


def all_characters():
    """Built-ins followed by user characters (a user character replaces a built-in of the same name)."""
    user = load_user()
    user_names = {c["name"] for c in user}
    out = [dict(c, builtin=True) for c in BUILTIN if c["name"] not in user_names]
    out += [dict(c, builtin=False) for c in user]
    return out
