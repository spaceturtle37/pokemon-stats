
import pandas as pd
import json
import re
import unicodedata

df = pd.read_csv("../data/pokedex_complete.csv")

with open("../data/pokemon_evolution.json", encoding="utf-8") as f:
    evolution = json.load(f)


def to_species_key(name):
    """Convert a Pokémon display name into a PokéAPI species identifier."""

    name = str(name).strip().casefold()

    name = name.replace("♀", "-f")
    name = name.replace("♂", "-m")

    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode("ascii")

    name = re.sub(r"[^a-z0-9]+", "-", name)

    aliases = {
        "farfetch-d": "farfetchd",
        "sirfetch-d": "sirfetchd",
    }

    name = aliases.get(name, name)

    return name.strip("-")


def base_name(name):
    name = str(name).strip().casefold()

    # Form names are separated from base names by multiple spaces.
    return re.split(r"\s{2,}", name, maxsplit=1)[0].strip()

missing = df[
    ~df["Name"].apply(
        lambda name: to_species_key(
            re.split(r"\s{2,}", str(name).strip().casefold(), maxsplit=1)[0]
        ) in evolution
    )
    & ~df["isMega"]
].copy()


missing["Base Name"] = missing["Name"].apply(base_name)

missing["Base Found"] = missing["Base Name"].apply(
    lambda name: to_species_key(name) in evolution
)

print("Missing records:", len(missing))
print("Base species found:", missing["Base Found"].sum())
print("Base species not found:", (~missing["Base Found"]).sum())

print("\nExamples without matching base species:")

print(
    missing.loc[
        ~missing["Base Found"],
        ["Name", "Base Name"]
    ].to_string(index=False)
)

check_names = [
    "Farfetch'd",
    "Farfetch'd  Galarian Farfetch'd",
    "Sirfetch'd",
    "Mime Jr.",
    "Mr. Mime",
    "Mr. Rime",
    "Nidoran♀",
    "Nidoran♂",
]

print("\nEvolution stage checks:")

print(
    df.loc[
        df["Name"].isin(check_names),
        ["Name", "Number of Stages", "Stage", "isLastStage"]
    ].to_string(index=False)
)