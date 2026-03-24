"""ApartmentGuide.com scraper for State College, PA.

ApartmentGuide and Rent.com are sister sites (same parent company),
so they share the same HTML structure. We reuse the parsing functions
from rent_com.py — same tags, same data-tid attributes, same JSON-LD format.
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import random
from datetime import date

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from database import insert_listings, init_db

# Reuse parsing functions from rent_com scraper
from rent_com import parse_price, parse_bedrooms, parse_sqft, parse_baths, detect_amenities

BASE_URL = "https://www.apartmentguide.com/apartments/Pennsylvania/State-College/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def scrape_page(url):
    """Scrape one page of ApartmentGuide results."""
    response = requests.get(url, headers=HEADERS, timeout=15)
    print(f"  Fetching: {url} (Status: {response.status_code})")

    if response.status_code != 200:
        return [], False

    soup = BeautifulSoup(response.text, "html.parser")
    cards = soup.find_all("li", attrs={"data-tid": lambda v: v and v.startswith("srp_card")})
    listings = []

    for card in cards:
        # JSON-LD for name, address, URL
        ld_script = card.find("script", type="application/ld+json")
        if not ld_script:
            continue
        ld_data = json.loads(ld_script.text)

        name = ld_data.get("name", "")
        address_data = ld_data.get("address", {})
        address = address_data.get("streetAddress", "")
        city = address_data.get("addressLocality", "State College")
        listing_url = ld_data.get("url", "")

        card_text = card.get_text(separator=" ", strip=True)
        amenities = detect_amenities(card_text)

        bed_detail = card.find(attrs={"data-tid": "bed-count-details"})
        if not bed_detail:
            continue

        bed_paragraphs = bed_detail.find_all("p")

        if bed_paragraphs:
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
                            "source": "apartmentguide.com",
                            "url": f"{listing_url}#bd{bedrooms}",
                            "date_scraped": str(date.today()),
                        })
        else:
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
                    "source": "apartmentguide.com",
                    "url": listing_url,
                    "date_scraped": str(date.today()),
                })

    has_next = any("page-" in a["href"] for a in soup.find_all("a", href=True))
    return listings, has_next


def scrape_all():
    """Scrape all pages of State College apartments from ApartmentGuide."""
    print("Starting ApartmentGuide scraper for State College, PA...")
    all_listings = []
    page = 1

    while page <= 10:
        if page == 1:
            url = BASE_URL
        else:
            url = f"{BASE_URL}page-{page}/"

        print(f"\nPage {page}:")
        listings, has_next = scrape_page(url)
        all_listings.extend(listings)
        print(f"  Found {len(listings)} listing rows on this page")

        if not has_next:
            break

        page += 1
        time.sleep(random.uniform(3, 5))

    print(f"\n{'='*50}")
    print(f"Total listing rows scraped: {len(all_listings)}")
    return all_listings


if __name__ == "__main__":
    init_db()
    listings = scrape_all()
    if listings:
        insert_listings(listings)
