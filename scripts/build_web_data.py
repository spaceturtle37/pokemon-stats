
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "pokedex_complete.csv"
OUTPUT_FILE = ROOT / "website" / "data" / "pokemon.json"
POKEMON_FORM_CACHE_DIR = ROOT / "data" / "raw" / "pokeapi" / "pokemon-form"

STAT_COLUMNS = [
    "total",
    "hp",
    "attack",
    "defense",
    "sp_atk",
    "sp_def",
    "speed",
]


def convert_pokemon(row):
    """Convert one consolidated CSV record into a website record."""

    name = row["name"].strip()
    types = row["type"].split()

    pokemon_id = row["pokemon_id"].strip()
    image_url = row["image_url"].strip()

    image_file_path = row["image_file_path"].strip()

    # Keep local image paths for compatibility during migration.
    if not image_file_path:
        raise ValueError(f"Missing local image path for {name}")

    image_file = ROOT / image_file_path

    if not image_file.is_file():
        raise FileNotFoundError(
            f"Image not found for {name}: {image_file_path}"
        )

    pokedex_number = int(row["pokedex_number"])

    image_file_number = (
        int(float(row["image_file_number"]))
        if row["image_file_number"].strip()
        else None
    )

    pokemon = {
        # Canonical identifiers
        "pokemon_id": pokemon_id or None,
        "pokedex_number": pokedex_number,

        # Image information
        "image_url": image_url or None,
        "image_file_number": image_file_number,
        "image_file_path": image_file_path,

        # Display information
        "name": name,
        "type_1": types[0] if types else "",
        "type_2": types[1] if len(types) > 1 else "",
        "number_of_types": 2 if len(types) > 1 else 1,

        # Existing browser image path
        "image": f"../{Path(image_file_path).as_posix()}",

        # Backward compatibility with existing frontend
        "Number": pokedex_number,
        "Pokemon ID": pokemon_id,
        "Name": name,
        "Image": f"../{Path(image_file_path).as_posix()}",
        "Type 1": types[0] if types else "",
        "Type 2": types[1] if len(types) > 1 else "",
    }

    # Pokémon stats
    for stat in STAT_COLUMNS:
        pokemon[stat] = int(row[stat])

    # Boolean and evolution metadata
    boolean_fields = [
        "is_mega",
        "is_default_variety",
        "is_legendary",
        "is_mythical",
        "is_baby",
        "is_last_stage",
    ]

    for field in boolean_fields:
        value = row[field].strip().casefold()
        pokemon[field] = value in ("true", "1")

    numeric_fields = [
        "species_id",
        "generation_introduced",
        "evolution_line_generation",
        "evolution_chain_id",
        "number_of_stages",
        "stage",
    ]

    for field in numeric_fields:
        value = row[field].strip()
        pokemon[field] = int(float(value)) if value else None

    for field in ["height_m", "weight_kg"]:
        value = row.get(field, "").strip()
        pokemon[field] = float(value) if value else None

    text_fields = [
        "species",
        "region",
        "regional_form",
        "form",
    ]

    for field in text_fields:
        value = row[field].strip()
        pokemon[field] = value or None

    pokemon["is_alternate"] = any(
        marker in name.casefold()
        for marker in [
            "alolan",
            "galarian",
            "hisuian",
            "paldean",
            "partner",
            "breed",
        ]
    )

    # Temporary compatibility with the previous frontend.
    pokemon["isMega"] = pokemon["is_mega"]
    pokemon["isAlternate"] = pokemon["is_alternate"]

    return pokemon


def load_gigantamax_pokemon_ids():
    """Return base Pokémon variety IDs that have a Gigantamax form."""
    if not POKEMON_FORM_CACHE_DIR.is_dir():
        raise FileNotFoundError(
            f"Missing PokéAPI form cache: {POKEMON_FORM_CACHE_DIR}. "
            "Run scripts/download_pokeapi.py --resource pokemon-form first."
        )

    gigantamax_ids = set()
    for path in POKEMON_FORM_CACHE_DIR.glob("*.json"):
        if path.name.endswith("_list.json"):
            continue
        with path.open(encoding="utf-8") as file:
            form = json.load(file)
        identifiers = " ".join([
            str(form.get("name") or ""),
            str(form.get("form_name") or ""),
        ]).casefold()
        if "gigantamax" not in identifiers and "gmax" not in identifiers:
            continue
        pokemon = form.get("pokemon") or {}
        pokemon_id = pokemon.get("name")
        if pokemon_id:
            base_id = pokemon_id.removesuffix("-gmax").removesuffix("-gigantamax")
            gigantamax_ids.add(base_id)

    if not gigantamax_ids:
        raise RuntimeError(
            "No Gigantamax forms were found in the cached PokéAPI pokemon-form records. "
            "Refresh the form cache with scripts/download_pokeapi.py --resource pokemon-form --refresh."
        )
    return gigantamax_ids

def main():
    evolution_file = ROOT / "data" / "processed" / "pokemon_evolution.json"
    if not evolution_file.is_file():
        raise FileNotFoundError(
            f"Missing evolution metadata: {evolution_file}. Run scripts/build_evolution_data.py first."
        )
    with evolution_file.open(encoding="utf-8") as file:
        evolution_data = json.load(file)

    gigantamax_ids = load_gigantamax_pokemon_ids()

    if not evolution_data or not all(
        "evolution_categories" in record and "evolution_triggers" in record
        for record in evolution_data.values()
    ):
        raise RuntimeError(
            "Evolution metadata is outdated. Run scripts/build_evolution_data.py "
            "again before building website data."
        )

    with INPUT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        pokemon_data = []
        for row in reader:
            pokemon = convert_pokemon(row)
            species_key = str(
                pokemon.get("species") or pokemon.get("pokemon_id") or ""
            ).strip().casefold().replace(" ", "-")
            evolution = evolution_data.get(species_key, {})
            categories = list(evolution.get("evolution_categories", []))
            form_name = " ".join([
                str(pokemon.get("form") or ""),
                str(pokemon.get("name") or ""),
                str(pokemon.get("pokemon_id") or ""),
            ]).casefold()
            if pokemon.get("is_mega"):
                categories = ["Mega"]
            elif (
                pokemon.get("pokemon_id") in gigantamax_ids
                or "gigantamax" in form_name
                or "gmax" in form_name
            ):
                categories.append("Gigantamax")
            pokemon["evolution_categories"] = sorted(set(categories or ["Unknown"]))
            pokemon["evolution_triggers"] = evolution.get("evolution_triggers", [])
            pokemon_data.append(pokemon)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            pokemon_data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Exported {len(pokemon_data)} Pokémon entries.")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
