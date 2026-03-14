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
from database import insert_listings, upsert_listing, get_unique_property_urls, init_db

BASE_URL = "https://www.rent.com/pennsylvania/state-college-apartments"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def parse_price(price_str):
    """Extract numeric rent from strings like '$1,210+' → 1210.0"""
    match = re.search(r"\$([\d,]+)", price_str)
    if match:
        return float(match.group(1).replace(",", ""))
    return None


def parse_bedrooms(bed_str):
    """Convert bedroom strings to integers: 'Stu'→0, '1 bd'→1, '2+ bd'→2, '3 Beds'→3"""
    bed_str = bed_str.strip().lower()
    if "stu" in bed_str:
        return 0
    match = re.search(r"(\d+)", bed_str)
    if match:
        return int(match.group(1))
    return None


def parse_sqft(text):
    """Extract sqft from strings like '1,256 Sqft' → 1256"""
    match = re.search(r"([\d,]+)\s*sqft", text, re.IGNORECASE)
    if match:
        return int(match.group(1).replace(",", ""))
    return None


def parse_baths(text):
    """Extract bath count from strings like '3 Baths' → 3.0"""
    match = re.search(r"(\d+)\s*bath", text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def detect_amenities(text):
    """Check for common amenities in the listing text."""
    text_lower = text.lower()
    return {
        "has_parking": 1 if any(w in text_lower for w in ["parking", "garage"]) else 0,
        "has_laundry": 1 if any(w in text_lower for w in ["laundry", "washer", "dryer"]) else 0,
        "pets_allowed": 1 if any(w in text_lower for w in ["pet", "dog", "cat"]) else 0,
        "has_gym": 1 if any(w in text_lower for w in ["fitness", "gym", "exercise"]) else 0,
    }


def scrape_page(url):
    """Scrape one page of Rent.com search results. Returns a list of listing dicts."""
    response = requests.get(url, headers=HEADERS, timeout=15)
    print(f"  Fetching: {url} (Status: {response.status_code})")

    if response.status_code != 200:
        print(f"  Failed to fetch page")
        return [], None

    soup = BeautifulSoup(response.text, "html.parser")
    cards = soup.find_all("li", attrs={"data-tid": lambda v: v and v.startswith("srp_card")})
    listings = []

    for card in cards:
        # --- Name, address, URL from JSON-LD ---
        ld_script = card.find("script", type="application/ld+json")
        if not ld_script:
            continue
        ld_data = json.loads(ld_script.text)

        name = ld_data.get("name", "")
        address_data = ld_data.get("address", {})
        address = address_data.get("streetAddress", "")
        city = address_data.get("addressLocality", "State College")
        listing_url = ld_data.get("url", "")

        # --- Full card text for amenity detection ---
        card_text = card.get_text(separator=" ", strip=True)
        amenities = detect_amenities(card_text)

        # --- Bedroom/price breakdown ---
        bed_detail = card.find(attrs={"data-tid": "bed-count-details"})
        if not bed_detail:
            continue

        bed_paragraphs = bed_detail.find_all("p")

        if bed_paragraphs:
            # Multi-unit format: each <p> has a bedroom type and price
            # e.g. <p><span>1 bd</span><span>$1,315+</span></p>
            # We create one row per bedroom option
            for p in bed_paragraphs:
                spans = p.find_all("span")
                if len(spans) >= 2:
                    bedrooms = parse_bedrooms(spans[0].text)
                    rent = parse_price(spans[1].text)
                    if rent is not None:
                        listings.append({
                            "rent": rent,
                            "bedrooms": bedrooms,
                            "bathrooms": None,
                            "sqft": None,
                            "name": name,
                            "address": address,
                            "city": city,
                            "state": "PA",
                            **amenities,
                            "source": "rent.com",
                            "url": f"{listing_url}#bd{bedrooms}",
                            "date_scraped": str(date.today()),
                        })
        else:
            # Single listing format: spans with "3 Beds", "3 Baths", "1,256 Sqft"
            detail_text = bed_detail.get_text(separator=" ", strip=True)
            bedrooms = parse_bedrooms(detail_text)
            bathrooms = parse_baths(detail_text)
            sqft = parse_sqft(detail_text)

            main_price = card.find(attrs={"data-tid": "listing-price-text"})
            rent = parse_price(main_price.text) if main_price else None

            if rent is not None:
                listings.append({
                    "rent": rent,
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                    "sqft": sqft,
                    "name": name,
                    "address": address,
                    "city": city,
                    "state": "PA",
                    **amenities,
                    "source": "rent.com",
                    "url": listing_url,
                    "date_scraped": str(date.today()),
                })

    # --- Pagination: check if a next page exists ---
    has_next = False
    for a in soup.find_all("a", href=True):
        if "page-" in a["href"]:
            has_next = True
            break

    return listings, has_next


def scrape_all():
    """Scrape all pages of State College apartments from Rent.com."""
    print("Starting Rent.com scraper for State College, PA...")
    all_listings = []
    page = 1

    while page <= 10:
        if page == 1:
            url = BASE_URL
        else:
            url = f"{BASE_URL}/page-{page}"

        print(f"\nPage {page}:")
        listings, has_next = scrape_page(url)
        all_listings.extend(listings)
        print(f"  Found {len(listings)} listing rows on this page")

        if not has_next:
            break

        page += 1
        time.sleep(2)

    print(f"\n{'='*50}")
    print(f"Total listing rows scraped: {len(all_listings)}")
    return all_listings


def scrape_detail_page(url):
    """Scrape a single listing's detail page for floor plans with exact specs.
    Returns a list of listing dicts — one per floor plan.
    """
    response = requests.get(url, headers=HEADERS, timeout=15)
    if response.status_code != 200:
        print(f"  Failed ({response.status_code}): {url}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")

    # --- Property info ---
    name_el = soup.find(attrs={"data-tid": "property-title"})
    name = name_el.text.strip() if name_el else ""

    addr_el = soup.find(attrs={"data-tid": "pdpKeyInfo_address"})
    address = addr_el.text.strip() if addr_el else ""
    city = "State College"
    if ", " in address:
        parts = address.rsplit(", ", 2)
        if len(parts) >= 2:
            address = parts[0]

    # --- Amenities from the full page text ---
    page_text = soup.get_text(separator=" ", strip=True)
    amenities = detect_amenities(page_text)

    # --- Floor plans: each is a button with data-tid="floor-plans" ---
    plans = soup.find_all(attrs={"data-tid": "floor-plans"})
    listings = []

    for plan in plans:
        group = plan.find(attrs={"role": "group"})
        if not group:
            continue

        # Bedroom count from the specs section
        specs_div = group.find("div", class_="_5ee8e268")
        if not specs_div:
            continue
        specs = [p.text.strip() for p in specs_div.find_all("p")]
        specs_text = " ".join(specs)

        bedrooms = parse_bedrooms(specs_text)
        bathrooms = parse_baths(specs_text)
        sqft = parse_sqft(specs_text)

        # Price — take the lower end of any range like "$1,250 - $1,285"
        price_div = group.find("div", class_="_d4a512e9")
        rent = parse_price(price_div.text) if price_div else None

        # Floor plan name for unique URL
        plan_name = group.find("div", class_="_c670b8fe")
        plan_label = plan_name.text.strip().replace(" ", "-") if plan_name else str(len(listings))

        if rent is not None:
            listings.append({
                "rent": rent,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "sqft": sqft,
                "name": name,
                "address": address,
                "city": city,
                "state": "PA",
                **amenities,
                "source": "rent.com",
                "url": f"{url}#plan-{plan_label}",
                "date_scraped": str(date.today()),
            })

    return listings


def scrape_details():
    """Visit each property's detail page to get enriched floor plan data."""
    property_urls = get_unique_property_urls()
    print(f"\nScraping detail pages for {len(property_urls)} properties...")

    all_listings = []
    for i, url in enumerate(property_urls):
        print(f"  [{i+1}/{len(property_urls)}] {url.split('/')[-1]}")
        plans = scrape_detail_page(url)
        all_listings.extend(plans)
        print(f"    → {len(plans)} floor plans found")
        # Randomized delay: looks less like a bot, reduces rate limiting
        time.sleep(random.uniform(3, 6))

    print(f"\nTotal floor plans from detail pages: {len(all_listings)}")
    return all_listings


if __name__ == "__main__":
    init_db()

    # Step 1: Search pages (broad net — get all property URLs)
    print("=" * 50)
    print("STEP 1: Scraping search results...")
    print("=" * 50)
    search_listings = scrape_all()
    if search_listings:
        insert_listings(search_listings)

    # Step 2: Detail pages (go deep — get exact specs per floor plan)
    print("\n" + "=" * 50)
    print("STEP 2: Scraping detail pages for floor plans...")
    print("=" * 50)
    detail_listings = scrape_details()
    if detail_listings:
        upserted = 0
        for listing in detail_listings:
            upsert_listing(listing)
            upserted += 1
        print(f"Upserted {upserted} floor plan listings")

    # Summary
    from database import get_all_listings
    all_data = get_all_listings()
    print(f"\n{'=' * 50}")
    print(f"DATABASE SUMMARY")
    print(f"{'=' * 50}")
    print(f"Total listings: {len(all_data)}")
    with_sqft = sum(1 for r in all_data if r["sqft"])
    with_baths = sum(1 for r in all_data if r["bathrooms"])
    print(f"With sqft: {with_sqft}/{len(all_data)}")
    print(f"With bathrooms: {with_baths}/{len(all_data)}")
