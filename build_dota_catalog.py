"""Refresh the Valve hero roster and the index of original voice samples."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

VALVE = "https://www.dota2.com/datafeed/herolist?language=english"
ARCHIVE = "https://huggingface.co/api/datasets/Sqls1/dota2-sounds/tree/main/"


def read_json(url):
    with urlopen(url, timeout=25) as response:
        return json.load(response)


def sample(folder):
    paths = [
        item["path"] for item in read_json(f"{ARCHIVE}{folder}?limit=1000")
        if item["path"].endswith((".mp3", ".wav"))
    ]
    return min(paths, key=lambda path: (
        next((index for index, tag in enumerate(("_spawn_", "_select_", "_move_", "_attack_"))
              if tag in path), 4),
        path,
    ), default=None)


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
        work = {hero["id"]: pool.submit(sample, folders[folder])
                for hero in roster
                if (folder := aliases.get(hero["id"], hero["id"])) in folders}
        for hero in roster:
            if hero["id"] in work:
                hero["sample"] = work[hero["id"]].result()
    missing = [hero["id"] for hero in roster if not hero.get("sample")]
    print(f"{len(roster) - len(missing)}/{len(roster)} samples; missing: {missing}")
    Path(__file__).with_name("dota_heroes.json").write_text(
        json.dumps(sorted(roster, key=lambda hero: hero["name"].casefold()), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
