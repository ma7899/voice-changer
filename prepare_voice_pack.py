"""Download and verify the local Dota 2 reference and preview pack."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json

import soundfile as sf

from catalog import HERO_CDN, artwork, voice_sample
from neural import HERE, RUNTIME
from seed_worker import reference


def prepare(hero):
    ref = reference(hero["id"])
    if sf.info(ref).frames <= 0:
        raise ValueError("The neural reference is empty.")
    voice_sample(hero["sample"])
    artwork(HERO_CDN + hero["id"] + ".png", (230, 83))


def main():
    heroes = json.loads((HERE / "dota_heroes.json").read_text(encoding="utf-8"))
    failures = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        work = {pool.submit(prepare, hero): hero for hero in heroes}
        for job in as_completed(work):
            try:
                job.result()
            except (OSError, RuntimeError, ValueError) as error:
                failures.append((work[job]["name"], str(error)))
    for name, error in failures:
        print(f"{name}: {error}")
    print(f"Verified {len(heroes) - len(failures)}/{len(heroes)} offline hero packs.")
    if not failures:
        (RUNTIME / "offline-voice-pack").touch()
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
