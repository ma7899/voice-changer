"""Live microphone effects inspired by Dota 2 hero voices."""

_STYLE_GROUPS = [
    (dict(pitch=-4, low_db=4, mid_db=2, drive=1.6),
     "axe beastmaster brewmaster centaur earth_spirit earthshaker jakiro juggernaut kunkka "
     "magnataur mars omniknight spirit_breaker sven tusk ursa skeleton_king dawnbreaker"),
    (dict(pitch=-7, sub_pitch=-12, sub_mix=.32, growl_rate=29, growl_depth=.23,
          drive=2.4, low_db=5, high_db=-4, output_gain_db=-2),
     "alchemist bristleback chaos_knight doom_bringer huskar life_stealer lion night_stalker ogre_magi "
     "primal_beast sand_king slardar terrorblade tidehunter tiny abyssal_underlord"),
    (dict(pitch=-3, highpass=180, mid_freq=1750, mid_db=3, lowpass=6200, drive=1.6),
     "antimage bloodseeker bounty_hunter chen disruptor dragon_knight drow_ranger ember_spirit "
     "gyrocopter invoker legion_commander lone_druid lycan mirana monkey_king phantom_assassin "
     "phantom_lancer silencer snapfire templar_assassin troll_warlord windrunner zuus"),
    (dict(pitch=4, highpass=260, mid_freq=2200, mid_db=4, drive=1.3),
     "batrider clinkz dazzle grimstroke hoodwink kez meepo pangolier pugna riki rubick shadow_shaman "
     "slark sniper techies tinker witch_doctor"),
    (dict(pitch=5, high_pitch=9, high_mix=.12, highpass=200, high_db=3,
          reverb_size=.5, reverb_mix=.16),
     "crystal_maiden enchantress lina luna marci naga_siren puck queenofpain skywrath_mage"),
    (dict(pitch=-4, sub_pitch=-8, sub_mix=.2, echo_ms=145, echo_feedback=.25,
          echo_mix=.19, reverb_size=.66, reverb_mix=.28, high_db=-3),
     "abaddon ancient_apparition bane broodmother dark_seer death_prophet elder_titan enigma "
     "faceless_void lich medusa muerta furion necrolyte nevermore shadow_demon spectre treant "
     "vengefulspirit visage void_spirit warlock winter_wyvern"),
    (dict(pitch=-1, ring_freq=58, ring_mix=.38, highpass=240, mid_freq=1700,
          mid_db=4, echo_ms=27, echo_mix=.18),
     "arc_warden rattletrap leshrac morphling nyx_assassin oracle obsidian_destroyer "
     "razor shredder venomancer viper weaver"),
    (dict(pitch=6, high_pitch=12, high_mix=.27, ring_freq=130, ring_mix=.2,
          highpass=280, reverb_size=.65, reverb_mix=.24),
     "dark_willow wisp phoenix storm_spirit"),
    (dict(pitch=-2, low_db=4, mid_freq=1900, mid_db=3, drive=1.5,
          reverb_size=.64, reverb_mix=.22),
     "keeper_of_the_light largo ringmaster"),
    (dict(pitch=-5, sub_pitch=-12, sub_mix=.35, growl_rate=26, growl_depth=.22,
          drive=2.4, low_db=5, mid_freq=700, mid_db=3, high_db=-5, lowpass=6000,
          reverb_size=.2, reverb_mix=.08, output_gain_db=-2),
     "pudge undying"),
]

_VARIATIONS = {
    "axe": dict(pitch=-5, drive=2.1, growl_rate=22, growl_depth=.13),
    "crystal_maiden": dict(pitch=4, echo_ms=92, echo_mix=.12),
    "doom_bringer": dict(pitch=-9, sub_mix=.48, reverb_size=.8, reverb_mix=.29),
    "drow_ranger": dict(pitch=2, lowpass=5100, high_db=-4, reverb_mix=.1),
    "enigma": dict(pitch=-8, sub_mix=.38, reverb_size=.85, reverb_mix=.36),
    "invoker": dict(pitch=-1, low_db=2, reverb_size=.48, reverb_mix=.15),
    "largo": dict(pitch=-3, high_db=-2, echo_ms=180, echo_mix=.16),
    "lina": dict(pitch=3, mid_freq=2200, mid_db=3, drive=1.5, reverb_mix=.08),
    "marci": dict(pitch=7, high_mix=.2, reverb_mix=.06),
    "nevermore": dict(pitch=-8, ring_freq=43, ring_mix=.17, sub_mix=.4),
    "phantom_assassin": dict(pitch=1, high_db=-3, reverb_mix=.12),
    "queenofpain": dict(pitch=2, sub_mix=.17, drive=1.7, echo_mix=.16),
    "ringmaster": dict(pitch=-1, mid_db=5, echo_ms=125, echo_mix=.22),
    "rattletrap": dict(ring_freq=48, ring_mix=.59, bits=10),
    "tiny": dict(pitch=-10, growl_rate=15, lowpass=2800),
    "undying": dict(pitch=-7, growl_rate=15, reverb_mix=.18),
    "wisp": dict(ring_freq=240, ring_mix=.5),
}


def _build_effects():
    effects = {}
    for base, members in _STYLE_GROUPS:
        for position, hero_id in enumerate(members.split()):
            # Keep each voice in its style's range while varying register and presence.
            params = {
                **base,
                "pitch": base["pitch"] + (position % 5 - 2) * .5,
                "mid_freq": base.get("mid_freq", 1200) + (position // 5 - 2) * 150,
                "mid_db": base.get("mid_db", 1.5),
            }
            params.update(_VARIATIONS.get(hero_id, {}))
            effects[hero_id] = params
    return effects


_HERO_PARAMS = _build_effects()


_AMOUNTS = ("sub_mix", "high_mix", "growl_depth", "ring_mix", "echo_mix", "reverb_mix")
_EQ = ("low_db", "mid_db", "high_db")


def hybrid_params(classic: dict, intensity: float = 1.0) -> dict:
    """Effects to run after neural conversion.

    The neural model already reproduces the character's timbre and pitch, so the
    pitch shift is dropped and distortion/EQ are softened; layering, growl, ring
    modulation, echo and reverb (which the model does not reproduce reliably)
    are kept. `intensity` (0..1.5) scales every effect amount.
    """
    out = {key: value for key, value in classic.items()
           if key not in ("pitch", "input_gain_db", "gate_db")}
    for key in ("sub_mix", "growl_depth"):
        if key in out:
            out[key] *= 0.6
    for key in _EQ:
        if key in out:
            out[key] *= 0.5
    if "drive" in out:
        out["drive"] = 1.0 + (out["drive"] - 1.0) * 0.5
    return scale_effects(out, intensity)


def scale_effects(params: dict, intensity: float) -> dict:
    """Scale effect amounts, EQ and distortion of a (hybrid) profile; 1.0 = unchanged."""
    k = max(0.0, min(1.5, float(intensity)))
    out = dict(params)
    for key in _AMOUNTS:
        if key in out:
            out[key] = min(1.0, out[key] * k)
    for key in _EQ:
        if key in out:
            out[key] *= k
    if "drive" in out:
        out["drive"] = 1.0 + (out["drive"] - 1.0) * k
    if "bits" in out:
        out["bits"] = 16.0 - (16.0 - out["bits"]) * min(1.0, k)
    return out


def hybrid_effect(hero_id: str, intensity: float = 1.0) -> dict:
    return hybrid_params(_HERO_PARAMS.get(hero_id, {}), intensity)


def hero_effect(hero):
    hero_id = hero["id"]
    return {
        "hero_id": hero_id,
        "name": hero["name"],
        "desc": "Dota 2 · Approximate live microphone effect",
        "params": dict(_HERO_PARAMS[hero_id]),
        "builtin": True,
    }
