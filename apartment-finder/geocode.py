"""Geocode apartment addresses and calculate distance to Penn State campus.

Geocoding = converting a street address into latitude/longitude coordinates.
We use the free Nominatim service (OpenStreetMap) via the geopy library.

Once we have coordinates, we calculate the straight-line distance to
Old Main (center of Penn State campus) using the Haversine formula.
"""

import pandas as pd
import json
import os
import time
from geopy.geocoders import Nominatim
from geopy.distance import geodesic

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CLEAN_CSV = os.path.join(DATA_DIR, "apartments_clean.csv")
CACHE_FILE = os.path.join(DATA_DIR, "geocode_cache.json")
OUTPUT_CSV = os.path.join(DATA_DIR, "apartments_geocoded.csv")

# Three campus reference points — users pick which one matters to them
CAMPUS_LANDMARKS = {
    "Old Main": (40.7982, -77.8599),
    "HUB": (40.7983, -77.8561),
    "Westgate": (40.8032, -77.8637),
}

# Nominatim requires a descriptive user-agent (not a generic one)
geolocator = Nominatim(user_agent="psu_apartment_project_student")


def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


def clean_address(addr):
    """Strip unit numbers and normalize for better geocoding results.
    '412 W Foster Ave unit 412A-FA' → '412 W Foster Ave, State College, PA'
    """
    if not addr or pd.isna(addr):
        return None

    import re

    # Remove "near ..." suffixes
    addr = re.split(r"\s+near\s+", addr, flags=re.IGNORECASE)[0]

    # Remove unit/apt suffixes
    addr = re.split(r"\s+(?:unit|apt|#|suite)\s*", addr, flags=re.IGNORECASE)[0]

    # Remove trailing numbers that look like unit numbers (e.g. "1015 Old Boalsburg Rd G5")
    addr = re.sub(r"\s+[A-Z]?\d+[A-Z]?$", "", addr)

    # Remove "219-221" style ranges → just use first number
    addr = re.sub(r"^(\d+)-\d+\s+", r"\1 ", addr)

    addr = addr.strip().rstrip(",")

    # Skip if it's clearly not a real address
    if not re.search(r"\d+\s+\w+", addr):
        return None

    # Add city/state for known PA towns
    known_towns = ["state college", "bellefonte", "lemont", "boalsburg",
                   "curwensville", "lewistown", "philipsburg"]
    has_town = any(t in addr.lower() for t in known_towns)
    if not has_town:
        addr += ", State College, PA"

    return addr


def geocode_address(addr, cache):
    """Geocode a single address. Uses cache to avoid redundant API calls."""
    if addr in cache:
        return cache[addr]

    try:
        location = geolocator.geocode(addr, timeout=10)
        if location:
            result = {"lat": location.latitude, "lon": location.longitude}
            cache[addr] = result
            return result
    except Exception as e:
        print(f"    Error geocoding '{addr}': {e}")

    cache[addr] = None
    return None


def calculate_distance(lat, lon, landmark="Old Main"):
    """Distance in miles from the given point to a campus landmark."""
    return geodesic((lat, lon), CAMPUS_LANDMARKS[landmark]).miles


def geocode_dataset():
    df = pd.read_csv(CLEAN_CSV)
    cache = load_cache()
    print(f"Loaded {len(df)} listings, {len(cache)} cached geocode results\n")

    lats, lons = [], []
    # One distance column per landmark
    dist_cols = {name: [] for name in CAMPUS_LANDMARKS}
    geocoded_count = 0
    cached_count = 0

    for _, row in df.iterrows():
        addr = clean_address(row.get("address", ""))

        if not addr:
            lats.append(None)
            lons.append(None)
            for name in CAMPUS_LANDMARKS:
                dist_cols[name].append(None)
            continue

        was_cached = addr in cache
        result = geocode_address(addr, cache)

        if result:
            lats.append(result["lat"])
            lons.append(result["lon"])
            for name in CAMPUS_LANDMARKS:
                d = calculate_distance(result["lat"], result["lon"], name)
                dist_cols[name].append(round(d, 2))

            if was_cached:
                cached_count += 1
            else:
                geocoded_count += 1
                om_dist = calculate_distance(result["lat"], result["lon"], "Old Main")
                print(f"  Geocoded: {addr} → ({result['lat']:.4f}, {result['lon']:.4f}) = {om_dist:.1f} mi")
                time.sleep(1.1)
        else:
            lats.append(None)
            lons.append(None)
            for name in CAMPUS_LANDMARKS:
                dist_cols[name].append(None)
            if not was_cached:
                print(f"  Failed: {addr}")
                time.sleep(1.1)

    df["lat"] = lats
    df["lon"] = lons
    # Store all three distances + keep "distance_to_campus" as Old Main for backwards compat
    df["dist_old_main"] = dist_cols["Old Main"]
    df["dist_hub"] = dist_cols["HUB"]
    df["dist_westgate"] = dist_cols["Westgate"]
    df["distance_to_campus"] = dist_cols["Old Main"]

    save_cache(cache)

    # Summary
    has_dist = df["distance_to_campus"].notna().sum()
    print(f"\nGeocoding complete:")
    print(f"  New geocodes: {geocoded_count}")
    print(f"  From cache: {cached_count}")
    print(f"  Failed: {len(df) - has_dist}")
    print(f"  Coverage: {has_dist}/{len(df)} ({has_dist/len(df)*100:.0f}%)")

    if has_dist > 0:
        dist_col = df["distance_to_campus"].dropna()
        print(f"\nDistance to campus stats:")
        print(f"  Min:    {dist_col.min():.1f} miles")
        print(f"  Median: {dist_col.median():.1f} miles")
        print(f"  Max:    {dist_col.max():.1f} miles")

        # Show the rent vs distance relationship
        print(f"\nRent by distance bracket:")
        df_valid = df[df["distance_to_campus"].notna()].copy()
        df_valid["dist_bracket"] = pd.cut(
            df_valid["distance_to_campus"],
            bins=[0, 0.5, 1.0, 2.0, 5.0, float("inf")],
            labels=["<0.5mi", "0.5-1mi", "1-2mi", "2-5mi", "5+mi"]
        )
        for bracket in ["<0.5mi", "0.5-1mi", "1-2mi", "2-5mi", "5+mi"]:
            subset = df_valid[df_valid["dist_bracket"] == bracket]
            if len(subset) > 0:
                print(f"  {bracket:<8} n={len(subset):>3} | median rent ${subset['rent'].median():,.0f}")

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved to {OUTPUT_CSV}")
    return df


if __name__ == "__main__":
    geocode_dataset()
