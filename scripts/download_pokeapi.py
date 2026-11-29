
import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import requests


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
API_BASE = "https://pokeapi.co/api/v2"

POKEAPI_DIR = ROOT / "data" / "raw" / "pokeapi"

RESOURCE_DIRS = {
    "pokemon": POKEAPI_DIR / "pokemon",
    "pokemon-species": POKEAPI_DIR / "pokemon-species",
    "evolution-chain": POKEAPI_DIR / "evolution-chain",
    "pokemon-form": POKEAPI_DIR / "pokemon-form",
    "type": POKEAPI_DIR / "type",
}

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "pokemon-stats-data-project/1.0"
})

REQUEST_DELAY = 0.05
TIMEOUT = 30


# ---------------------------------------------------------
# JSON utilities
# ---------------------------------------------------------

def save_json(data, path):
    """Save an API response as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def load_json(path):
    """Load a cached JSON file."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def get_json(url):
    """Retrieve JSON from PokéAPI."""
    response = SESSION.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def get_resource_id(url):
    """Extract the numeric resource ID from a PokéAPI URL."""
    return url.rstrip("/").split("/")[-1]


# ---------------------------------------------------------
# API list retrieval
# ---------------------------------------------------------

def get_resource_list(resource, refresh=False):
    """
    Retrieve the complete paginated list for a resource.

    The list is cached as:
        resource/resource_list.json
    """

    folder = RESOURCE_DIRS[resource]
    list_file = folder / f"{resource.replace('-', '_')}_list.json"

    if list_file.exists() and not refresh:
        print(f"  Using cached list: {list_file.name}")
        return load_json(list_file)

    print(f"  Downloading {resource} list...")

    results = []
    url = f"{API_BASE}/{resource}/?limit=1000"

    while url:
        data = get_json(url)
        results.extend(data["results"])
        url = data["next"]

        time.sleep(REQUEST_DELAY)

    output = {
        "count": len(results),
        "results": results,
    }

    save_json(output, list_file)

    print(f"  Found {len(results)} resources.")

    return output


# ---------------------------------------------------------
# Individual resource caching
# ---------------------------------------------------------

def download_resource(resource, name, url, refresh=False):
    """
    Download one resource unless a valid cached copy exists.
    """

    folder = RESOURCE_DIRS[resource]
    filename = folder / f"{name}.json"

    if filename.exists() and not refresh:
        return "cached"

    try:
        data = get_json(url)
        save_json(data, filename)
        time.sleep(REQUEST_DELAY)
        return "downloaded"

    except Exception as error:
        print(f"  FAILED {resource}/{name}: {error}")
        return "failed"


def download_resource_group(resource, refresh=False):
    """Download every resource in a resource category."""

    print(f"\n===== {resource.upper()} =====")

    listing = get_resource_list(resource, refresh=refresh)

    counts = {
        "cached": 0,
        "downloaded": 0,
        "failed": 0,
    }

    for index, item in enumerate(listing["results"], start=1):
        name = item["name"]
        url = item["url"]

        result = download_resource(
            resource,
            name,
            url,
            refresh=refresh,
        )

        counts[result] += 1

        if index % 100 == 0:
            print(f"  Processed {index}/{len(listing['results'])}")

    print(
        f"  Complete: {counts['cached']} cached, "
        f"{counts['downloaded']} downloaded, "
        f"{counts['failed']} failed"
    )

    return counts


# ---------------------------------------------------------
# Evolution chain discovery
# ---------------------------------------------------------

def download_evolution_chains(refresh=False):
    """
    Discover evolution chains from cached species records.

    Each unique evolution chain is downloaded only once.
    """

    print("\n===== EVOLUTION CHAINS =====")

    species_folder = RESOURCE_DIRS["pokemon-species"]

    chain_urls = set()

    for path in species_folder.glob("*.json"):
        if path.name.endswith("_list.json"):
            continue

        try:
            species = load_json(path)
            chain_url = species.get("evolution_chain", {}).get("url")

            if chain_url:
                chain_urls.add(chain_url)

        except Exception as error:
            print(f"  Could not read {path.name}: {error}")

    print(f"  Unique evolution chains found: {len(chain_urls)}")

    counts = {
        "cached": 0,
        "downloaded": 0,
        "failed": 0,
    }

    for index, url in enumerate(sorted(chain_urls), start=1):
        chain_id = get_resource_id(url)

        result = download_resource(
            "evolution-chain",
            chain_id,
            url,
            refresh=refresh,
        )

        counts[result] += 1

        if index % 50 == 0:
            print(f"  Processed {index}/{len(chain_urls)}")

    print(
        f"  Complete: {counts['cached']} cached, "
        f"{counts['downloaded']} downloaded, "
        f"{counts['failed']} failed"
    )

    return counts


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Download and locally cache PokéAPI resources."
    )

    parser.add_argument(
        "--resource",
        choices=[
            "all",
            "pokemon",
            "pokemon-species",
            "evolution-chain",
            "pokemon-form",
            "type",
        ],
        default="all",
        help="Resource category to download.",
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Redownload resources even if cached.",
    )

    args = parser.parse_args()

    # Ensure all cache directories exist.
    for folder in RESOURCE_DIRS.values():
        folder.mkdir(parents=True, exist_ok=True)

    print("PokéAPI local data downloader")
    print("=============================")
    print(f"Project: {ROOT}")
    print(f"Resource: {args.resource}")
    print(f"Refresh: {args.refresh}")

    resources = (
        list(RESOURCE_DIRS.keys())
        if args.resource == "all"
        else [args.resource]
    )

    totals = {
        "cached": 0,
        "downloaded": 0,
        "failed": 0,
    }

    for resource in resources:

        if resource == "evolution-chain":
            # Evolution chains are discovered from species metadata.
            # Download them after the species records are available.
            continue

        counts = download_resource_group(
            resource,
            refresh=args.refresh,
        )

        for key in totals:
            totals[key] += counts[key]

    # Evolution chains depend on the species cache.
    if (
        args.resource in ("all", "evolution-chain")
        and RESOURCE_DIRS["pokemon-species"].exists()
    ):
        counts = download_evolution_chains(
            refresh=args.refresh,
        )

        for key in totals:
            totals[key] += counts[key]

    print("\n=============================")
    print("DOWNLOAD SUMMARY")
    print("=============================")
    print(f"Cached:     {totals['cached']}")
    print(f"Downloaded: {totals['downloaded']}")
    print(f"Failed:     {totals['failed']}")


if __name__ == "__main__":
    main()
