
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

STATS_FILE = ROOT / "data" / "raw" / "pokedex_stats.csv"
PICTURES_FILE = ROOT / "data" / "raw" / "pokedex_with_pictures.csv"

EVOLUTION_FILE = ROOT / "data" / "processed" / "pokemon_evolution.json"
METADATA_FILE = ROOT / "data" / "processed" / "pokemon_species_metadata.json"

POKEMON_CACHE_DIR = ROOT / "data" / "raw" / "pokeapi" / "pokemon"

OUTPUT_FILE = ROOT / "data" / "processed" / "pokedex_complete.csv"


# ============================================================
# FORM CLASSIFICATION
# ============================================================

REGIONAL_FORMS = [
    "Alolan",
    "Galarian",
    "Hisuian",
    "Paldean",
]

REGIONAL_SUFFIXES = {
    "alolan": "alola",
    "galarian": "galar",
    "hisuian": "hisui",
    "paldean": "paldea",
}

SPECIAL_FORMS = [
    "Mega",
    "Gigantamax",
    "Origin",
    "Attack",
    "Defense",
    "Speed",
    "Therian",
    "Incarnate",
    "Altered",
    "Sky",
    "Primal",
]


FORM_IMAGES = {
    "victreebel mega victreebel": "images/forms/mega-victreebel.jpg",
    "dragonite mega dragonite": "images/forms/mega-dragonite.jpg",
    "malamar mega malamar": "images/forms/mega-malamar.jpg",
    "hawlucha mega hawlucha": "images/forms/mega-hawlucha.jpg",
}


# ============================================================
# EVOLUTION OVERRIDES
# ============================================================

EVOLUTION_OVERRIDES = {
    "farfetch'd  galarian farfetch'd": {
        "number_of_stages": 2,
        "stage": 1,
    },
    "sirfetch'd": {
        "number_of_stages": 2,
        "stage": 2,
    },
}


# ============================================================
# SPECIES METADATA FIELDS
# ============================================================

METADATA_FIELDS = [
    "species",
    "species_id",
    "generation_introduced",
    "evolution_line_generation",
    "region",
    "regional_form",
    "evolution_chain_id",
    "is_default_variety",
    "is_legendary",
    "is_mythical",
    "is_baby",
]


# ============================================================
# NAME AND ID FUNCTIONS
# ============================================================

def normalize_name(name):
    """Normalize display names for matching."""

    return re.sub(r"\s+", " ", str(name)).strip().casefold()


def to_species_key(name):
    """Convert a Pokémon name into a PokéAPI-style identifier."""

    name = str(name).strip().casefold()

    name = name.replace("♀", "-f")
    name = name.replace("♂", "-m")

    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode("ascii")

    name = re.sub(r"[^a-z0-9]+", "-", name).strip("-")

    aliases = {
        "farfetch-d": "farfetchd",
        "sirfetch-d": "sirfetchd",
    }

    return aliases.get(name, name)



# ============================================================
# FORM FUNCTIONS
# ============================================================

def get_regional_form(name):
    """Identify regional forms from display names."""

    name = str(name).casefold()

    if "white-striped basculin" in name:
        return "Hisuian"

    for form in REGIONAL_FORMS:
        if form.casefold() in name:
            return form

    return None


def get_special_form(name):
    """Identify special forms from display names."""

    name = str(name).casefold()

    for form in SPECIAL_FORMS:
        if form.casefold() in name:
            return form

    return None


# ============================================================
# METADATA MATCHING
# ============================================================

def add_candidate(candidates, value):
    """Add a nonempty, unique metadata key candidate."""

    if value and value not in candidates:
        candidates.append(value)


def regional_suffix_candidate(name):
    """
    Convert a regional display name into a PokéAPI variety key.

    Examples:
        Galarian Zigzagoon -> zigzagoon-galar
        Alolan Meowth      -> meowth-alola
        Hisuian Growlithe  -> growlithe-hisui
    """

    key = to_species_key(name)

    for regional_name, suffix in REGIONAL_SUFFIXES.items():
        prefix = regional_name + "-"

        if key.startswith(prefix):
            base = key[len(prefix):]
            return f"{base}-{suffix}"

    return None


def metadata_candidates(name, pokemon_id):
    """Generate possible PokéAPI variety identifiers."""

    candidates = []

    # First try the generated individual Pokémon ID.
    add_candidate(candidates, pokemon_id)

    original_name = str(name).strip()

    # Some source names use two spaces to separate the base
    # species from its form description.
    parts = re.split(r"\s{2,}", original_name, maxsplit=1)

    if len(parts) == 2:
        base_name, form_name = parts

        base_key = to_species_key(base_name)
        form_key = to_species_key(form_name)

        add_candidate(candidates, form_key)
        add_candidate(candidates, regional_suffix_candidate(form_name))

        for regional_name, suffix in REGIONAL_SUFFIXES.items():
            if form_key.startswith(regional_name + "-"):
                add_candidate(candidates, f"{base_key}-{suffix}")

    # Try the entire display name.
    name_key = to_species_key(original_name)

    add_candidate(candidates, name_key)
    add_candidate(candidates, regional_suffix_candidate(original_name))

    # White-Striped Basculin.
    if "white-striped basculin" in original_name.casefold():
        add_candidate(candidates, "basculin-white-striped")

    # Bloodmoon Ursaluna.
    if "bloodmoon ursaluna" in original_name.casefold():
        add_candidate(candidates, "ursaluna-bloodmoon")

    # Paldean Tauros breeds.
    if "paldean tauros" in original_name.casefold():
        breed = re.search(
            r"(combat|blaze|aqua)\s+breed",
            original_name,
            flags=re.IGNORECASE,
        )

        if breed:
            add_candidate(
                candidates,
                f"tauros-paldea-{breed.group(1).lower()}-breed",
            )

    # Additional suffix-style regional variants.
    if len(parts) == 2:
        base_key = to_species_key(parts[0])
        form_key = to_species_key(parts[1])

        if "white-striped" in form_key:
            add_candidate(candidates, f"{base_key}-white-striped")

        if "bloodmoon" in form_key:
            add_candidate(candidates, f"{base_key}-bloodmoon")

    return candidates


# ============================================================
# POKEAPI VARIETY ID RESOLUTION
# ============================================================

# Explicit translations for display names that do not follow
# PokéAPI's variety naming convention.

DISPLAY_NAME_TO_API_ID = {
    "Pikachu  Partner Pikachu": "pikachu-partner-cap",
    "Tauros  Combat Breed": "tauros-paldea-combat-breed",
    "Tauros  Blaze Breed": "tauros-paldea-blaze-breed",
    "Tauros  Aqua Breed": "tauros-paldea-aqua-breed",
    "Eevee  Partner Eevee": "eevee-starter",

    "Castform  Sunny Form": "castform-sunny",
    "Castform  Rainy Form": "castform-rainy",
    "Castform  Snowy Form": "castform-snowy",

    "Kyogre  Primal Kyogre": "kyogre-primal",
    "Groudon  Primal Groudon": "groudon-primal",

    "Deoxys  Normal Forme": "deoxys-normal",
    "Deoxys  Attack Forme": "deoxys-attack",
    "Deoxys  Defense Forme": "deoxys-defense",
    "Deoxys  Speed Forme": "deoxys-speed",

    "Burmy  Plant Cloak": "burmy",
    "Burmy  Sandy Cloak": "burmy",
    "Burmy  Trash Cloak": "burmy",

    "Wormadam  Plant Cloak": "wormadam-plant",
    "Wormadam  Sandy Cloak": "wormadam-sandy",
    "Wormadam  Trash Cloak": "wormadam-trash",

    "Rotom  Heat Rotom": "rotom-heat",
    "Rotom  Wash Rotom": "rotom-wash",
    "Rotom  Frost Rotom": "rotom-frost",
    "Rotom  Fan Rotom": "rotom-fan",
    "Rotom  Mow Rotom": "rotom-mow",

    "Dialga  Origin Forme": "dialga-origin",
    "Palkia  Origin Forme": "palkia-origin",
    "Giratina  Altered Forme": "giratina-altered",
    "Giratina  Origin Forme": "giratina-origin",

    "Shaymin  Land Forme": "shaymin-land",
    "Shaymin  Sky Forme": "shaymin-sky",

    "Basculin  Red-Striped Form": "basculin-red-striped",
    "Basculin  Blue-Striped Form": "basculin-blue-striped",

    "Darmanitan  Standard Mode": "darmanitan-standard",
    "Darmanitan  Zen Mode": "darmanitan-zen",
    "Darmanitan  Galarian Standard Mode": "darmanitan-galar-standard",
    "Darmanitan  Galarian Zen Mode": "darmanitan-galar-zen",

    "Frillish": "frillish-male",
    "Jellicent": "jellicent-male",

    "Tornadus  Incarnate Forme": "tornadus-incarnate",
    "Tornadus  Therian Forme": "tornadus-therian",
    "Thundurus  Incarnate Forme": "thundurus-incarnate",
    "Thundurus  Therian Forme": "thundurus-therian",
    "Landorus  Incarnate Forme": "landorus-incarnate",
    "Landorus  Therian Forme": "landorus-therian",

    "Kyurem  White Kyurem": "kyurem-white",
    "Kyurem  Black Kyurem": "kyurem-black",

    "Keldeo  Ordinary Form": "keldeo-ordinary",
    "Keldeo  Resolute Form": "keldeo-resolute",

    "Meloetta  Aria Forme": "meloetta-aria",
    "Meloetta  Pirouette Forme": "meloetta-pirouette",

    "Greninja  Ash-Greninja": "greninja-ash",
    "Pyroar": "pyroar-male",

    "Aegislash  Shield Forme": "aegislash-shield",
    "Aegislash  Blade Forme": "aegislash-blade",

    "Pumpkaboo  Average Size": "pumpkaboo-average",
    "Pumpkaboo  Small Size": "pumpkaboo-small",
    "Pumpkaboo  Large Size": "pumpkaboo-large",
    "Pumpkaboo  Super Size": "pumpkaboo-super",

    "Gourgeist  Average Size": "gourgeist-average",
    "Gourgeist  Small Size": "gourgeist-small",
    "Gourgeist  Large Size": "gourgeist-large",
    "Gourgeist  Super Size": "gourgeist-super",

    "Zygarde  50% Forme": "zygarde-50",
    "Zygarde  10% Forme": "zygarde-10",
    "Zygarde  Complete Forme": "zygarde-complete",

    "Hoopa  Hoopa Confined": "hoopa",

    "Oricorio  Baile Style": "oricorio-baile",
    "Oricorio  Pom-Pom Style": "oricorio-pom-pom",
    "Oricorio  Pa'u Style": "oricorio-pau",
    "Oricorio  Sensu Style": "oricorio-sensu",

    "Rockruff  Own Tempo Rockruff": "rockruff-own-tempo",

    "Lycanroc  Midday Form": "lycanroc-midday",
    "Lycanroc  Midnight Form": "lycanroc-midnight",
    "Lycanroc  Dusk Form": "lycanroc-dusk",

    "Wishiwashi  Solo Form": "wishiwashi-solo",
    "Wishiwashi  School Form": "wishiwashi-school",

    "Mimikyu": "mimikyu-disguised",

    "Necrozma  Dusk Mane Necrozma": "necrozma-dusk",
    "Necrozma  Dawn Wings Necrozma": "necrozma-dawn",
    "Necrozma  Ultra Necrozma": "necrozma-ultra",

    "Toxtricity  Amped Form": "toxtricity-amped",
    "Toxtricity  Low Key Form": "toxtricity-low-key",

    "Eiscue  Ice Face": "eiscue-ice",
    "Eiscue  Noice Face": "eiscue-noice",

    "Morpeko  Full Belly Mode": "morpeko-full-belly",
    "Morpeko  Hangry Mode": "morpeko-hangry",

    "Zacian  Hero of Many Battles": "zacian",
    "Zacian  Crowned Sword": "zacian-crowned",
    "Zamazenta  Hero of Many Battles": "zamazenta",
    "Zamazenta  Crowned Shield": "zamazenta-crowned",

    "Urshifu  Single Strike Style": "urshifu-single-strike",
    "Urshifu  Rapid Strike Style": "urshifu-rapid-strike",

    "Calyrex  Ice Rider": "calyrex-ice",
    "Calyrex  Shadow Rider": "calyrex-shadow",

    "Enamorus  Incarnate Forme": "enamorus-incarnate",
    "Enamorus  Therian Forme": "enamorus-therian",

    "Palafin  Zero Form": "palafin-zero",
    "Palafin  Hero Form": "palafin-hero",

    "Tatsugiri  Curly Form": "tatsugiri-curly",
    "Tatsugiri  Droopy Form": "tatsugiri-droopy",
    "Tatsugiri  Stretchy Form": "tatsugiri-stretchy",

    "Dudunsparce  Two-Segment Form": "dudunsparce-two-segment",
    "Dudunsparce  Three-Segment Form": "dudunsparce-three-segment",

    "Gimmighoul  Chest Form": "gimmighoul",
    "Gimmighoul  Roaming Form": "gimmighoul-roaming",

    "Ogerpon  Teal Mask": "ogerpon",

    "Terapagos  Normal Form": "terapagos",
    "Terapagos  Terastal Form": "terapagos-terastal",
    "Terapagos  Stellar Form": "terapagos-stellar",
}

# Minior's current dataset forms do not specify a color.
# Leave these unresolved rather than choosing an arbitrary color.
UNRESOLVED_DISPLAY_NAMES = {
    normalize_name("Minior  Meteor Form"),
    normalize_name("Minior  Core Form"),
}

DISPLAY_NAME_TO_API_ID = {
    normalize_name(name): api_id
    for name, api_id in DISPLAY_NAME_TO_API_ID.items()
}


def resolve_pokemon_id(name, pokemon_cache):
    """Resolve a display name to an actual cached PokéAPI variety ID."""

    normalized = normalize_name(name)

    if normalized in UNRESOLVED_DISPLAY_NAMES:
        return None

    explicit_id = DISPLAY_NAME_TO_API_ID.get(normalized)

    if explicit_id is not None:
        if explicit_id not in pokemon_cache:
            raise ValueError(
                f"Mapped PokéAPI ID is missing from cache: {explicit_id}"
            )
        return explicit_id

    # Handle Mega Evolutions.
    parts = re.split(r"\s{2,}", str(name).strip(), maxsplit=1)

    if len(parts) == 2:
        base_name, form_name = parts

        if form_name.casefold().startswith("mega "):
            base_key = to_species_key(base_name)
            suffix = form_name[5:].strip()

            # Remove the repeated species name from the Mega form.
            if suffix.casefold().startswith(base_name.casefold()):
                suffix = suffix[len(base_name):].strip()

            candidate = f"{base_key}-mega"

            if suffix:
                candidate += f"-{to_species_key(suffix)}"

            if candidate in pokemon_cache:
                return candidate

    # Try other possible identifiers, accepting only cached IDs.
    for candidate in metadata_candidates(name, None):
        if candidate in pokemon_cache:
            return candidate

    raise ValueError(
        f"Could not resolve Pokémon to a PokéAPI variety: {name}"
    )


def get_pokemon_image_url(pokemon):
    """Get the best available image URL from a cached PokéAPI record."""

    sprites = pokemon.get("sprites") or {}
    other = sprites.get("other") or {}

    candidates = [
        (other.get("official-artwork") or {}).get("front_default"),
        (other.get("home") or {}).get("front_default"),
        sprites.get("front_default"),
        (other.get("showdown") or {}).get("front_default"),
        (other.get("dream_world") or {}).get("front_default"),
    ]

    return next((url for url in candidates if url), None)


def get_measurement_for_row(row, field, pokemon_cache):
    """Read a variety measurement, falling back to its base species if needed."""
    pokemon_id = row.get("pokemon_id")
    record = pokemon_cache.get(pokemon_id) if pd.notna(pokemon_id) else None
    if record is None:
        base_name = str(row.get("name") or "").strip().split("  ", 1)[0]
        record = pokemon_cache.get(to_species_key(base_name))
        if record is None and base_name.casefold() == "minior":
            record = pokemon_cache.get("minior-red")
    value = record.get(field) if record else None
    return value / 10 if value is not None else None


def load_pokemon_cache():
    """Load cached Pokémon records, indexed by canonical PokéAPI name."""

    cache = {}

    for path in POKEMON_CACHE_DIR.glob("*.json"):
        if path.name == "pokemon_list.json":
            continue

        with open(path, encoding="utf-8") as file:
            pokemon = json.load(file)

        if isinstance(pokemon, dict) and pokemon.get("name"):
            cache[pokemon["name"]] = pokemon

    return cache


def resolve_species_metadata(name, pokemon_id, metadata):
    """
    Find the most specific matching PokéAPI variety.

    Exact variety matches take priority. If none exists,
    fall back to the base species metadata.
    """

    candidates = metadata_candidates(name, pokemon_id)

    for candidate in candidates:
        if candidate in metadata:
            return metadata[candidate], candidate, False

    # Determine the base species name.
    original_name = str(name).strip()
    parts = re.split(r"\s{2,}", original_name, maxsplit=1)

    if len(parts) == 2:
        base_name = parts[0]
    else:
        base_name = original_name

    base_key = to_species_key(base_name)

    # Remove a regional prefix if the name uses one.
    for regional_name in REGIONAL_SUFFIXES:
        prefix = regional_name + "-"

        if base_key.startswith(prefix):
            base_key = base_key[len(prefix):]

    if base_key in metadata:
        return metadata[base_key], base_key, True

    return None, None, False


# ============================================================
# EVOLUTION FUNCTIONS
# ============================================================

def get_evolution_data(name, evolution_data, metadata_record=None):
    """Retrieve evolutionary information for a Pokémon."""

    normalized = normalize_name(name)

    # Begin with the normal evolution lookup.
    lookup_name = normalized

    # Mega forms inherit their base species' evolution stage.
    if " mega " in lookup_name:
        lookup_name = lookup_name.split(" mega ", 1)[0].strip()

    else:
        parts = re.split(
            r"\s{2,}",
            str(name).strip().casefold(),
            maxsplit=1,
        )

        if len(parts) > 1:
            form_name = parts[1]

            # Galarian Farfetch'd has its own evolutionary line.
            if "galarian farfetch'd" in form_name:
                lookup_name = "farfetch'd"
            else:
                lookup_name = parts[0]

    species_key = to_species_key(lookup_name)

    info = evolution_data.get(species_key, {}).copy()

    # Apply explicit overrides.
    if normalized in EVOLUTION_OVERRIDES:
        info.update(EVOLUTION_OVERRIDES[normalized])

    # Use metadata chain ID if the evolution record lacks one.
    if (
        info.get("evolution_chain_id") is None
        and metadata_record is not None
    ):
        info["evolution_chain_id"] = metadata_record.get(
            "evolution_chain_id"
        )

    return {
        "evolution_chain_id": info.get("evolution_chain_id"),
        "number_of_stages": info.get("number_of_stages", 1),
        "stage": info.get("stage", 1),
    }


# ============================================================
# MAIN DATA BUILDER
# ============================================================

def main():

    # --------------------------------------------------------
    # Load source data
    # --------------------------------------------------------

    stats = pd.read_csv(STATS_FILE)
    pictures = pd.read_csv(PICTURES_FILE)

    with open(EVOLUTION_FILE, encoding="utf-8") as file:
        evolution_data = json.load(file)

    with open(METADATA_FILE, encoding="utf-8") as file:
        metadata = json.load(file)

    pokemon_cache = load_pokemon_cache()
    print("Cached PokéAPI varieties:", len(pokemon_cache))

    # --------------------------------------------------------
    # Standardize source columns
    # --------------------------------------------------------

    stats = stats.rename(
        columns={
            "#": "pokedex_number",
            "Name": "name",
            "Type": "type",
            "Total": "total",
            "HP": "hp",
            "Attack": "attack",
            "Defense": "defense",
            "Sp. Atk": "sp_atk",
            "Sp. Def": "sp_def",
            "Speed": "speed",
        }
    )

    pictures = pictures.rename(
        columns={
            "Index": "pokedex_number",
            "Image": "image_file_path",
            "Name": "name",
        }
    )

    stats["pokedex_number"] = stats["pokedex_number"].astype(int)
    pictures["pokedex_number"] = pictures["pokedex_number"].astype(int)

    # --------------------------------------------------------
    # Match Pokémon records and images
    # --------------------------------------------------------

    stats["_name_key"] = stats["name"].apply(normalize_name)
    pictures["_name_key"] = pictures["name"].apply(normalize_name)

    keys = ["pokedex_number", "_name_key"]

    pictures["image_file_number"] = (
        pictures["image_file_path"]
        .str.extract(r"/(\d+)\.png$")[0]
        .astype("Int64")
    )

    image_lookup = pictures[
        keys + ["image_file_number", "image_file_path"]
    ]

    complete = stats.merge(
        image_lookup,
        on=keys,
        how="left",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # Apply dedicated image overrides
    # --------------------------------------------------------

    for name, image_path in FORM_IMAGES.items():

        complete.loc[
            complete["_name_key"] == name,
            "image_file_path",
        ] = image_path

    # --------------------------------------------------------
    # Resolve canonical PokéAPI variety IDs and image URLs
    # --------------------------------------------------------

    complete["pokemon_id"] = complete["name"].apply(
        lambda name: resolve_pokemon_id(name, pokemon_cache)
    )

    complete["image_url"] = complete["pokemon_id"].apply(
        lambda pokemon_id: (
            get_pokemon_image_url(pokemon_cache[pokemon_id])
            if pd.notna(pokemon_id)
            else None
        )
    )

    # PokéAPI stores height in decimeters and weight in hectograms.
    complete["height_m"] = complete.apply(
        lambda row: get_measurement_for_row(row, "height", pokemon_cache), axis=1
    )
    complete["weight_kg"] = complete.apply(
        lambda row: get_measurement_for_row(row, "weight", pokemon_cache), axis=1
    )

    # Duplicate IDs are temporarily permitted for Burmy.
    duplicate_ids = complete[
        complete["pokemon_id"].notna()
        & complete["pokemon_id"].duplicated(keep=False)
    ]

    if not duplicate_ids.empty:
        print("\nDuplicate PokéAPI variety IDs (temporary exceptions):")
        print(
            duplicate_ids[
                ["pokedex_number", "name", "pokemon_id"]
            ].to_string(index=False)
        )

    # --------------------------------------------------------
    # Identify Mega and other forms
    # --------------------------------------------------------

    complete["is_mega"] = complete["name"].str.contains(
        " Mega ",
        regex=False,
        case=False,
    )

    complete["_detected_regional_form"] = complete["name"].apply(
        get_regional_form
    )

    complete["form"] = complete["name"].apply(
        get_special_form
    )

    # --------------------------------------------------------
    # Match species metadata
    # --------------------------------------------------------

    metadata_results = complete.apply(
        lambda row: resolve_species_metadata(
            row["name"],
            row["pokemon_id"],
            metadata,
        ),
        axis=1,
    )

    complete["_metadata_record"] = metadata_results.apply(
        lambda result: result[0]
    )

    complete["_metadata_key"] = metadata_results.apply(
        lambda result: result[1]
    )

    complete["_metadata_fallback"] = metadata_results.apply(
        lambda result: result[2]
    )

    for field in METADATA_FIELDS:

        complete[field] = complete["_metadata_record"].apply(
            lambda record: record.get(field)
            if isinstance(record, dict)
            else None
        )

    complete["regional_form"] = complete["regional_form"].combine_first(
        complete["_detected_regional_form"]
    )

    

    # --------------------------------------------------------
    # Add evolutionary information
    # --------------------------------------------------------

    evolution_info = complete.apply(
        lambda row: get_evolution_data(
            row["name"],
            evolution_data,
            row["_metadata_record"],
        ),
        axis=1,
    )

    complete["evolution_chain_id"] = evolution_info.apply(
        lambda info: info["evolution_chain_id"]
    )

    complete["number_of_stages"] = evolution_info.apply(
        lambda info: info["number_of_stages"]
    )

    complete["stage"] = evolution_info.apply(
        lambda info: info["stage"]
    )

    complete["is_last_stage"] = (
        complete["stage"] == complete["number_of_stages"]
    )

    # --------------------------------------------------------
    # Check image files
    # --------------------------------------------------------

    complete["_image_exists"] = complete["image_file_path"].apply(
        lambda path: (ROOT / path).is_file()
        if pd.notna(path)
        else False
    )

    missing_images = complete[~complete["_image_exists"]]

    # --------------------------------------------------------
    # Report results
    # --------------------------------------------------------

    print("Pokémon records:", len(complete))
    print("Unique Pokémon IDs:", complete["pokemon_id"].nunique())

    print("Unresolved Pokémon IDs:", complete["pokemon_id"].isna().sum())
    print("Missing PokéAPI image URLs:", complete["image_url"].isna().sum())

    unresolved = complete[complete["pokemon_id"].isna()]

    if not unresolved.empty:
        print("\nUnresolved Pokémon:")
        print(
            unresolved[
                ["pokedex_number", "name"]
            ].to_string(index=False)
        )

    print(
        "Missing image paths:",
        complete["image_file_path"].isna().sum(),
    )

    print("Missing physical image files:", len(missing_images))

    print(
        "Exact metadata matches:",
        (~complete["_metadata_fallback"] & complete["_metadata_record"].notna()).sum(),
    )

    print(
        "Base-species metadata fallbacks:",
        complete["_metadata_fallback"].sum(),
    )

    missing_metadata = complete[
        complete["_metadata_record"].isna()
    ]

    print("Missing metadata records:", len(missing_metadata))

    if not missing_metadata.empty:
        print("\nPokémon without metadata matches:")

        print(
            missing_metadata[
                ["pokedex_number", "name", "pokemon_id"]
            ].to_string(index=False)
        )

    print("\nRegional form counts:")

    print(
        complete["regional_form"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nSpecial form counts:")

    print(
        complete["form"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nMetadata fallback examples:")

    fallback_examples = complete[
        complete["_metadata_fallback"]
    ]

    if not fallback_examples.empty:
        print(
            fallback_examples[
                ["name", "pokemon_id", "_metadata_key"]
            ].head(20).to_string(index=False)
        )

    print(
        "Missing PokéAPI image URLs:",
        complete["image_url"].isna().sum(),
    )

    # --------------------------------------------------------
    # Remove temporary columns
    # --------------------------------------------------------

    complete = complete.drop(
        columns=[
            "_name_key",
            "_metadata_record",
            "_metadata_key",
            "_metadata_fallback",
            "_image_exists",
            "_detected_regional_form",
        ]
    )

    # --------------------------------------------------------
    # Export complete Pokédex
    # --------------------------------------------------------

    complete.to_csv(OUTPUT_FILE, index=False)

    print(f"\nExported: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
