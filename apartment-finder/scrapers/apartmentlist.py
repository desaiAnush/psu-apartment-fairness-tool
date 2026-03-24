"""ApartmentList.com scraper for State College, PA.

Uses a different strategy than Rent.com: instead of parsing HTML listing cards,
we extract structured JSON-LD data that the site embeds for search engines.
This is cleaner and more reliable — the data is already in machine-readable format.
"""

import requests
from bs4 import BeautifulSoup
import json
import re
import time
import random
from datetime import date

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from database import upsert_listing, init_db, get_all_listings

BASE_URL = "https://www.apartmentlist.com/pa/state-college"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# Same nearby-town list scrape_all.py already uses for Rent.com and ApartmentGuide.
# ApartmentList uses a consistent /pa/<city-slug> URL scheme site-wide, so we can
# reuse the same city slugs there.
NEARBY_CITIES = {
    "State College": "state-college",
    "Bellefonte": "bellefonte",
    "Boalsburg": "boalsburg",
    "University Park": "university-park",
}


def get_listing_urls(base_url=BASE_URL):
    """Collect all individual listing URLs from the search pages for one city."""
    all_urls = []
    page = 1
    city_path = base_url.replace("https://www.apartmentlist.com", "")

    while page <= 5:
        if page == 1:
            url = base_url
        else:
            url = f"{base_url}/page-{page}"

        print(f"  Search page {page}: {url}")
        resp = requests.get(url, headers=HEADERS, timeout=15)

        if resp.status_code != 200:
            print(f"    Failed ({resp.status_code}), stopping pagination")
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        found = 0

        for a in soup.find_all("a", href=True):
            href = a["href"]
            if (href.startswith(f"{city_path}/")
                    and "/c/" not in href
                    and "/page-" not in href
                    and "neighborhoods" not in href
                    and href.count("/") == 3):
                full_url = "https://www.apartmentlist.com" + href
                if full_url not in all_urls:
                    all_urls.append(full_url)
                    found += 1

        print(f"    Found {found} new listings")
        if found == 0:
            break

        page += 1
        time.sleep(random.uniform(2, 4))

    return all_urls


def get_listing_urls_all_cities():
    """Collect listing URLs across State College + nearby towns, deduped."""
    all_urls = []
    for city_name, slug in NEARBY_CITIES.items():
        print(f"\n{city_name}:")
        city_base_url = f"https://www.apartmentlist.com/pa/{slug}"
        urls = get_listing_urls(city_base_url)
        for u in urls:
            if u not in all_urls:
                all_urls.append(u)
    return all_urls


def parse_price(text):
    """Extract the lowest price from text like '$1,205 - $1,900'."""
    match = re.search(r"\$([\d,]+)", text)
    if match:
        return float(match.group(1).replace(",", ""))
    return None


def scrape_detail_page(url):
    """Scrape a single ApartmentList detail page using JSON-LD data."""
    resp = requests.get(url, headers=HEADERS, timeout=15)
    if resp.status_code != 200:
        print(f"    Failed ({resp.status_code})")
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    scripts = soup.find_all("script", type="application/ld+json")

    # Separate the property-level JSON-LD from individual unit JSON-LDs
    property_data = None
    unit_data = []

    for s in scripts:
        try:
            data = json.loads(s.string)
        except (json.JSONDecodeError, TypeError):
            continue

        ld_type = data.get("@type", "")

        if ld_type == "ApartmentComplex":
            property_data = data
        elif isinstance(ld_type, list) and "Apartment" in ld_type:
            unit_data.append(data)

    if not property_data:
        return []

    # Extract property-level info
    name = property_data.get("name", "")
    address_data = property_data.get("address", {})
    address = address_data.get("streetAddress", "")
    city = address_data.get("addressLocality", "State College")

    # Detect amenities from the property-level amenityFeature list
    amenity_names = []
    for feat in property_data.get("amenityFeature", []):
        if feat.get("value"):
            amenity_names.append(feat.get("name", "").lower())
    amenity_text = " ".join(amenity_names)

    amenities = {
        "has_parking": 1 if any(w in amenity_text for w in ["parking", "garage"]) else 0,
        "has_laundry": 1 if any(w in amenity_text for w in ["laundry", "washer", "dryer"]) else 0,
        "pets_allowed": 1 if any(w in amenity_text for w in ["pet", "dog", "cat"]) else 0,
        "has_gym": 1 if any(w in amenity_text for w in ["fitness", "gym", "exercise"]) else 0,
    }

    # Also check pets from unit data
    for unit in unit_data:
        if unit.get("petsAllowed"):
            amenities["pets_allowed"] = 1

    # Extract prices from the page HTML (JSON-LD doesn't include prices)
    page_text = soup.get_text(separator=" ", strip=True)
    all_prices = re.findall(r"\$([\d,]+)", page_text)
    all_prices = [float(p.replace(",", "")) for p in all_prices]
    # Filter to reasonable rent range
    rent_prices = [p for p in all_prices if 400 <= p <= 5000]

    listings = []

    if unit_data:
        # We have individual unit/floor plan data
        for unit in unit_data:
            bedrooms = unit.get("numberOfBedrooms")
            bathrooms = unit.get("numberOfBathroomsTotal")
            if bathrooms:
                bathrooms = float(bathrooms)
            unit_name = unit.get("name", "")
            unit_id = unit.get("@id", "").split("#")[-1]

            # Try to find a matching price — look for price near this unit's section
            # Since prices in HTML aren't explicitly linked to units in JSON-LD,
            # we assign the median rent price as a reasonable estimate
            rent = None
            if rent_prices:
                rent = sorted(rent_prices)[len(rent_prices) // 2]

            listings.append({
                "rent": rent,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "sqft": None,
                "name": name,
                "address": address,
                "city": city,
                "state": "PA",
                **amenities,
                "source": "apartmentlist.com",
                "url": f"{url}#{unit_id}",
                "date_scraped": str(date.today()),
            })
    else:
        # No unit breakdown — single listing
        rent = sorted(rent_prices)[0] if rent_prices else None
        listings.append({
            "rent": rent,
            "bedrooms": None,
            "bathrooms": None,
            "sqft": None,
            "name": name,
            "address": address,
            "city": city,
            "state": "PA",
            **amenities,
            "source": "apartmentlist.com",
            "url": url,
            "date_scraped": str(date.today()),
        })

    return listings


def scrape_all():
    """Main scraping pipeline for ApartmentList — State College + nearby towns."""
    print("Starting ApartmentList scraper for State College, PA + nearby towns...")

    print("\nStep 1: Collecting listing URLs from search pages...")
    listing_urls = get_listing_urls_all_cities()
    print(f"\nFound {len(listing_urls)} unique listings to scrape")

    print("\nStep 2: Scraping individual listing pages...")
    all_listings = []

    for i, url in enumerate(listing_urls):
        slug = url.split("/")[-1]
        print(f"  [{i+1}/{len(listing_urls)}] {slug}")
        listings = scrape_detail_page(url)
        all_listings.extend(listings)
        print(f"    → {len(listings)} units found")
        time.sleep(random.uniform(3, 6))

    print(f"\nTotal units scraped: {len(all_listings)}")
    return all_listings


if __name__ == "__main__":
    init_db()
    listings = scrape_all()

    if listings:
        for listing in listings:
            upsert_listing(listing)
        print(f"\nUpserted {len(listings)} listings")

    all_data = get_all_listings()
    print(f"\nDatabase now has {len(all_data)} total listings")
