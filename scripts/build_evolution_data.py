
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


def process_chain(chain, stage, records):
    """Record every Pokémon and its evolutionary stage."""

    name = chain["species"]["name"]

    records[name] = {
        "stage": stage,
    }

    for evolution in chain["evolves_to"]:
        process_chain(evolution, stage + 1, records)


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

        process_chain(root, 1, family_records)

        number_of_stages = get_max_stage(root)

        for name, pokemon in family_records.items():

            stage = pokemon["stage"]

            evolution_data[name] = {
                "evolution_chain_id": int(chain_id),
                "number_of_stages": number_of_stages,
                "stage": stage,
                "is_last_stage": stage == number_of_stages,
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
