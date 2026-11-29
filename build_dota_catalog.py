"""Refresh the Valve hero roster and the index of original voice samples."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

VALVE = "https://www.dota2.com/datafeed/herolist?language=english"
ARCHIVE = "https://huggingface.co/api/datasets/Sqls1/dota2-sounds/tree/main/"
DEFAULT_VOICE = {"pudge": "pud", "axe": "axe", "crystalmaiden": "cm"}


def read_json(url):
    with urlopen(url, timeout=25) as response:
        return json.load(response)


def archive_files(folder):
    url = f"{ARCHIVE}{folder}?limit=1000"
    while url:
        with urlopen(url, timeout=25) as response:
            yield from json.load(response)
            following = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
            url = following.group(1) if following else None


def samples(folder):
    files = [
        item for item in archive_files(folder)
        if item["path"].endswith((".mp3", ".wav"))
    ]
    speech = [item for item in files if any(tag in item["path"]
              for tag in ("_move_", "_select_", "_spawn_", "_attack_"))]
    base_voice = [item for item in speech if not any(tag in item["path"].rsplit("/", 1)[-1]
                  for tag in ("arc_", "arcana", "persona", "auto_", "jung_", "toy_", "_wolf_", "_pain_"))]
    prefix = DEFAULT_VOICE.get(folder.rsplit("/", 1)[-1])
    standard = [item for item in base_voice if prefix and re.match(
        rf"{prefix}_(move|select|spawn|attack)_", item["path"].rsplit("/", 1)[-1])]
    voice = standard or base_voice or speech or files
    preview = min((item["path"] for item in voice), key=lambda path: (
        next((index for index, tag in enumerate(("_spawn_", "_select_", "_move_", "_attack_"))
              if tag in path), 4),
        path,
    ), default=None)
    references = [item["path"] for item in sorted(voice,
                  key=lambda item: (-item.get("size", 0), item["path"]))[:5]]
    return preview, references


def main():
    heroes = read_json(VALVE)["result"]["data"]["heroes"]
    folders = {item["path"].rsplit("/", 1)[-1]: item["path"]
               for item in read_json(f"{ARCHIVE}sounds/vo?limit=1000")}
    aliases = {
        "crystal_maiden": "crystalmaiden",
        "drow_ranger": "drowranger",
        "obsidian_destroyer": "outworld_destroyer",
        "pangolier": "pangolin",
        "sand_king": "sandking",
        "shadow_shaman": "shadowshaman",
        "storm_spirit": "stormspirit",
        "witch_doctor": "witchdoctor",
    }
    roster = [{"id": hero["name"].removeprefix("npc_dota_hero_"),
               "name": hero["name_loc"], "attribute": hero["primary_attr"]} for hero in heroes]
    with ThreadPoolExecutor(max_workers=10) as pool:
        work = {hero["id"]: pool.submit(samples, folders[folder])
                for hero in roster
                if (folder := aliases.get(hero["id"], hero["id"])) in folders}
        for hero in roster:
            if hero["id"] in work:
                hero["sample"], hero["references"] = work[hero["id"]].result()
    missing = [hero["id"] for hero in roster if not hero.get("sample")]
    print(f"{len(roster) - len(missing)}/{len(roster)} samples; missing: {missing}")
    Path(__file__).with_name("dota_heroes.json").write_text(
        json.dumps(sorted(roster, key=lambda hero: hero["name"].casefold()), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
