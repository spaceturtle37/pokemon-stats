
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SPECIES_DIR = ROOT / "data" / "raw" / "pokeapi" / "pokemon-species"
SPECIES_LIST_FILE = SPECIES_DIR / "pokemon_species_list.json"

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "pokemon_species_metadata.json"


# Standard region associated with each generation.
GENERATION_REGIONS = {
    1: "Kanto",
    2: "Johto",
    3: "Hoenn",
    4: "Sinnoh",
    5: "Unova",
    6: "Kalos",
    7: "Alola",
    8: "Galar",
    9: "Paldea",
}


# Regional forms have their own introduction generation and region.
REGIONAL_FORMS = {
    "-alola": ("Alolan", 7, "Alola"),
    "-galar": ("Galarian", 8, "Galar"),
    "-hisui": ("Hisuian", 8, "Hisui"),
    "-paldea": ("Paldean", 9, "Paldea"),
}


# New species introduced in Hisui, rather than regional forms.
HISUI_SPECIES = {
    "wyrdeer",
    "kleavor",
    "ursaluna",
    "basculegion",
    "sneasler",
    "overqwil",
    "enamorus",
}


# Explicit exceptions whose variety names do not use regional suffixes.
SPECIAL_FORMS = {
    "basculin-white-striped": {
        "generation_introduced": 8,
        "region": "Hisui",
        "regional_form": "Hisuian",
    },
    "ursaluna-bloodmoon": {
        "generation_introduced": 9,
        "region": "Kitakami",
        "regional_form": None,
    },
}


def get_generation_number(generation):
    """Extract the generation number from a PokéAPI generation URL."""

    if not generation:
        return None

    match = re.search(r"generation-(\d+)", generation["name"])

    if match:
        return int(match.group(1))

    match = re.search(r"/generation/(\d+)/", generation["url"])

    return int(match.group(1)) if match else None


def get_evolution_chain_id(chain):
    """Extract the evolution chain ID from its URL."""

    if not chain:
        return None

    match = re.search(r"/evolution-chain/(\d+)/", chain["url"])

    return int(match.group(1)) if match else None


def load_species_list():
    """Load the species index from the local PokéAPI archive."""

    if not SPECIES_LIST_FILE.exists():
        raise FileNotFoundError(
            f"Species index not found: {SPECIES_LIST_FILE}"
        )

    with SPECIES_LIST_FILE.open(encoding="utf-8") as file:
        return json.load(file)["results"]


def load_species_data(species):
    """Load one species record from the local archive."""

    name = species["name"]
    path = SPECIES_DIR / f"{name}.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing species record: {path}"
        )

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def get_form_metadata(pokemon_name, species_name, species_generation):
    """Determine introduction generation, region, and regional form."""

    generation = species_generation
    region = GENERATION_REGIONS.get(generation)
    regional_form = None

    # Detect standard regional forms by variety-name suffix.
    for suffix, values in REGIONAL_FORMS.items():
        if pokemon_name.endswith(suffix):
            regional_form, generation, region = values
            break

    # Check the species name rather than the variety name.
    # This handles male/female and other named varieties.
    if species_name in HISUI_SPECIES:
        region = "Hisui"

    # Apply explicit variety-level exceptions last.
    if pokemon_name in SPECIAL_FORMS:
        override = SPECIAL_FORMS[pokemon_name]

        generation = override["generation_introduced"]
        region = override["region"]
        regional_form = override["regional_form"]

    return generation, region, regional_form


def build_species_records(species_list):
    """Load species information and collect evolutionary-chain IDs."""

    species_data = []

    for index, species in enumerate(species_list, start=1):
        data = load_species_data(species)

        species_data.append({
            "species": data["name"],
            "species_id": data["id"],
            "generation_introduced": get_generation_number(
                data["generation"]
            ),
            "evolution_chain_id": get_evolution_chain_id(
                data["evolution_chain"]
            ),
            "is_legendary": data["is_legendary"],
            "is_mythical": data["is_mythical"],
            "is_baby": data["is_baby"],
            "varieties": data["varieties"],
        })

        if index % 100 == 0:
            print(f"Processed {index}/{len(species_list)} species")

    return species_data


def build_chain_generations(species_data):
    """Find the earliest species generation in each evolution chain."""

    chain_generations = {}

    for species in species_data:
        chain_id = species["evolution_chain_id"]
        generation = species["generation_introduced"]

        if chain_id is None or generation is None:
            continue

        current = chain_generations.get(chain_id)

        if current is None or generation < current:
            chain_generations[chain_id] = generation

    return chain_generations


def build_variety_metadata(species_data, chain_generations):
    """Build metadata for every individual Pokémon variety."""

    metadata = {}

    for species in species_data:
        chain_id = species["evolution_chain_id"]

        line_generation = chain_generations.get(chain_id)

        for variety in species["varieties"]:
            pokemon_name = variety["pokemon"]["name"]

            generation, region, regional_form = get_form_metadata(
                pokemon_name,
                species["species"],
                species["generation_introduced"],
            )

            if pokemon_name in metadata:
                raise ValueError(
                    f"Duplicate Pokémon variety found: {pokemon_name}"
                )

            metadata[pokemon_name] = {
                "species": species["species"],
                "species_id": species["species_id"],
                "generation_introduced": generation,
                "evolution_line_generation": line_generation,
                "region": region,
                "regional_form": regional_form,
                "evolution_chain_id": chain_id,
                "is_default_variety": variety["is_default"],
                "is_legendary": species["is_legendary"],
                "is_mythical": species["is_mythical"],
                "is_baby": species["is_baby"],
            }

    return metadata


def main():
    print("Loading local Pokémon species index...")

    species_list = load_species_list()

    print("Species in index:", len(species_list))
    print("Reading cached species records...")

    species_data = build_species_records(species_list)

    print("\nBuilding evolutionary-line generations...")

    chain_generations = build_chain_generations(species_data)

    print("Evolution chains:", len(chain_generations))

    print("\nBuilding Pokémon variety metadata...")

    metadata = build_variety_metadata(
        species_data,
        chain_generations,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("\nMetadata generation complete!")
    print("Species processed:", len(species_data))
    print("Pokémon varieties:", len(metadata))
    print("Evolution chains:", len(chain_generations))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
