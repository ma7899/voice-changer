"""Download, clean and prepare the local Dota 2 voice packs.

    python prepare_voice_pack.py                    # every hero (Seed-VC refs + voice packs + MeanVC2)
    python prepare_voice_pack.py --heroes pudge axe # selected heroes
    python prepare_voice_pack.py --representative   # the 8 heroes used for quality tuning
    python prepare_voice_pack.py --no-neural        # audio packs only (no MeanVC2 embeddings)
    python prepare_voice_pack.py --skip-seed        # skip the Seed-VC reference cache

Everything is cached by content hash; re-running only redoes what changed.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

import soundfile as sf

from catalog import HERO_CDN, SOUND_CDN, artwork, media_bytes, voice_sample
from hero_effects import hybrid_effect
import neural
from neural import HERE, RUNTIME
import voice_pack

REPRESENTATIVE = ["invoker", "antimage", "axe", "pudge", "nevermore", "terrorblade",
                  "rattletrap", "ancient_apparition"]


def prepare_seed(hero):
    """Original Seed-VC reference + preview + portrait cache (unchanged behaviour)."""
    from seed_worker import reference

    ref = reference(hero["id"])
    if sf.info(ref).frames <= 0:
        raise ValueError("The neural reference is empty.")
    voice_sample(hero["sample"])
    artwork(HERO_CDN + hero["id"] + ".png", (230, 83))


def prepare_pack(hero):
    """Cleaned reference, analysis and hybrid effect profile for one hero."""
    clips = list(dict.fromkeys([*hero.get("references", []), hero["sample"]]))
    data = []
    for clip in clips:
        try:
            data.append((clip, media_bytes(SOUND_CDN + clip)))
        except OSError:
            continue
    if not data:
        raise OSError("could not download any voice clips")
    directory = voice_pack.pack_dir("dota2", hero["id"])
    meta = {"id": hero["id"], "name": hero["name"], "game": "dota2"}
    voice_pack.prepare_audio(directory, meta, data, hybrid_effect(hero["id"]))
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heroes", nargs="*")
    parser.add_argument("--representative", action="store_true")
    parser.add_argument("--no-neural", action="store_true")
    parser.add_argument("--skip-seed", action="store_true")
    args = parser.parse_args(argv)

    heroes = json.loads((HERE / "dota_heroes.json").read_text(encoding="utf-8"))
    wanted = set(REPRESENTATIVE if args.representative else args.heroes or [])
    if wanted:
        unknown = wanted - {h["id"] for h in heroes}
        if unknown:
            raise SystemExit(f"Unknown hero ids: {sorted(unknown)}")
        heroes = [h for h in heroes if h["id"] in wanted]

    failures, packs = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {}
        for hero in heroes:
            jobs[pool.submit(prepare_pack, hero)] = (hero, "voice pack")
            if not args.skip_seed:
                jobs[pool.submit(prepare_seed, hero)] = (hero, "Seed-VC reference")
        for job in as_completed(jobs):
            hero, what = jobs[job]
            try:
                result = job.result()
                if what == "voice pack":
                    packs.append(result)
            except (OSError, RuntimeError, ValueError) as error:
                failures.append((hero["name"], what, str(error)))
    print(f"Audio packs ready: {len(packs)}/{len(heroes)}")

    if not args.no_neural:
        if neural.meanvc_ready():
            def show(msg):
                if msg["state"] in ("preparing", "prepared", "prepare_failed"):
                    print(f"  MeanVC2: {msg['detail']}")
            neural.run_worker(["prepare", *packs], on_message=show)
        else:
            print("MeanVC2 is not installed; skipped neural voices (run setup_meanvc2.ps1).")
    for d in packs:
        if not (d / "validation.json").exists() or args.no_neural or not neural.meanvc_ready():
            voice_pack.validate(d)

    bad = [d.name for d in packs if not (voice_pack.read_json(d / "validation.json") or {}).get("ok")]
    for name, what, error in failures:
        print(f"{name} ({what}): {error}")
    for name in bad:
        print(f"{name}: validation failed, see voice_packs/dota2/{name}/validation.json")
    print(f"Verified {len(packs) - len(bad)}/{len(heroes)} voice packs.")
    if not failures and not bad and not wanted and not args.skip_seed:
        (RUNTIME / "offline-voice-pack").touch()  # Seed-VC may now run fully offline
    return bool(failures or bad)


if __name__ == "__main__":
    raise SystemExit(main())
