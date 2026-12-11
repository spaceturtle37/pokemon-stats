
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "raw" / "pokeapi" / "evolution-chain"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "pokemon_evolution.json"


def load_evolution_chains():
    """Load all locally cached evolution-chain responses."""

    files = sorted(
        INPUT_DIR.glob("*.json"),
        key=lambda path: int(path.stem)
        if path.stem.isdigit()
        else float("inf"),
    )

    if not files:
        raise FileNotFoundError(
            f"No evolution-chain JSON files found in {INPUT_DIR}"
        )

    chains = []

    for path in files:
        with path.open(encoding="utf-8") as file:
            chains.append((path.stem, json.load(file)))

    return chains


def classify_evolution_details(details):
    """Map PokeAPI evolution requirements into the Stat Lab filter groups."""

    categories = set()
    triggers = set()

    special_conditions = (
        "time_of_day", "min_happiness", "min_affection", "min_beauty",
        "held_item", "item", "party_species", "party_type", "trade_species",
        "known_move", "known_move_type", "location", "needs_overworld_rain",
        "turn_upside_down", "relative_physical_stats", "gender",
        "min_steps", "min_damage", "overworld_weather",
    )

    for detail in details or []:
        trigger = (detail.get("trigger") or {}).get("name", "")
        if trigger:
            triggers.add(trigger.replace("-", " ").title())

        has_special_condition = any(
            detail.get(field) not in (None, False, "", 0)
            for field in special_conditions
        )
        if trigger == "level-up" and not has_special_condition:
            categories.add("Level Up")
        else:
            categories.add("Special Evolution")

    return sorted(categories or {"No Evolution"}), sorted(triggers)


def process_chain(chain, stage, records, evolution_details=None):
    """Record a Pokémon's stage and the method required to evolve into it."""

    name = chain["species"]["name"]
    categories, triggers = classify_evolution_details(evolution_details or [])

    records[name] = {
        "stage": stage,
        "evolution_categories": categories,
        "evolution_triggers": triggers,
    }

    for evolution in chain["evolves_to"]:
        process_chain(
            evolution,
            stage + 1,
            records,
            evolution.get("evolution_details", []),
        )


def get_max_stage(chain, stage=1):
    """Find the deepest stage in an evolutionary family."""

    if not chain["evolves_to"]:
        return stage

    return max(
        get_max_stage(evolution, stage + 1)
        for evolution in chain["evolves_to"]
    )


def main():
    print("Reading locally cached evolution chains...")

    chains = load_evolution_chains()

    print(f"Evolution chains found: {len(chains)}")

    evolution_data = {}

    for index, (chain_id, chain_data) in enumerate(chains, start=1):

        root = chain_data["chain"]

        family_records = {}

        process_chain(root, 1, family_records, [])

        number_of_stages = get_max_stage(root)

        for name, pokemon in family_records.items():

            stage = pokemon["stage"]

            evolution_data[name] = {
                "evolution_chain_id": int(chain_id),
                "number_of_stages": number_of_stages,
                "stage": stage,
                "is_last_stage": stage == number_of_stages,
                "evolution_categories": pokemon["evolution_categories"],
                "evolution_triggers": pokemon["evolution_triggers"],
            }

        if index % 50 == 0:
            print(f"Processed {index}/{len(chains)} chains")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            evolution_data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nEvolution data generated:", len(evolution_data))
    print("Exported:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
