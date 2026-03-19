"""Craigslist scraper for State College, PA.

Craigslist has the simplest HTML of any site we've scraped, but the data
is messier — beds/baths are embedded in free-text titles, not structured tags.
This teaches an important scraping concept: sometimes the hardest part isn't
getting the HTML, it's parsing unstructured text into structured data.
"""

import requests
from bs4 import BeautifulSoup
import re
import time
import random
from datetime import date

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from database import upsert_listing, init_db, get_all_listings

# The pennstate.craigslist.org region spans a lot more than just State College
# (Altoona, DuBois, Williamsport, etc. are all in the same CL region). Rather than
# search the whole region — which would pull in listings an hour+ from campus —
# we use CL's postal+radius search: 16801 is State College's zip, and a 10-mile
# radius comfortably covers Bellefonte, Boalsburg, Pine Grove Mills, and Lemont
# without pulling in towns nobody commutes to PSU from.
BASE_URL = "https://pennstate.craigslist.org/search/apa?postal=16801&search_distance=10"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
RESULTS_PER_PAGE = 120  # Craigslist's default page size for search results
MAX_PAGES = 8  # safety cap so a bad response doesn't loop forever

WORD_TO_NUM = {
    "studio": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5,
}


def parse_bedrooms_from_text(text):
    """Extract bedroom count from free-text like '3-Bedroom' or 'Three Bed'."""
    text_lower = text.lower()

    if "studio" in text_lower:
        return 0

    # Pattern: "3bd", "3 bd", "3bed", "3 bed", "3-bedroom", "3 bedroom", "3 br"
    match = re.search(r"(\d+)\s*[-]?\s*(?:bd|bed|br|bedroom)", text_lower)
    if match:
        return int(match.group(1))

    # Pattern: "three bedroom", "two bed"
    for word, num in WORD_TO_NUM.items():
        if re.search(rf"\b{word}\s*[-]?\s*(?:bd|bed|br|bedroom)", text_lower):
            return num

    return None


def parse_baths_from_text(text):
    """Extract bathroom count from free-text like '1.5 Bath' or '2ba'."""
    text_lower = text.lower()

    match = re.search(r"(\d+\.?\d*)\s*[-]?\s*(?:ba|bath|bth|bathroom)", text_lower)
    if match:
        return float(match.group(1))

    return None


def extract_address(title):
    """Try to extract a street address from the title.
    Craigslist titles often start with the address.
    """
    # Match patterns like "309 W Beaver Ave" or "124 S Water St"
    match = re.match(r"(\d+\s+[NSEW]?\.?\s*\w+(?:\s+\w+)?\s+(?:Ave|St|Dr|Ln|Rd|Blvd|Ct|Way|Cir))", title, re.I)
    if match:
        return match.group(1).strip()
    return ""


def scrape_search_page(offset):
    """Scrape one page of Craigslist search results, starting at result `offset`."""
    url = f"{BASE_URL}&s={offset}" if offset else BASE_URL
    # without the User-Agent header craigslist returns a captcha page
    resp = requests.get(url, headers=HEADERS, timeout=15)
    print(f"  Page at offset {offset} — Status: {resp.status_code}")

    if resp.status_code != 200:
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    results = soup.find_all("li", class_="cl-static-search-result")
    print(f"    Found {len(results)} listings")

    listings = []
    for result in results:
        title = result.get("title", "")
        link_el = result.find("a")
        detail_url = link_el["href"] if link_el else ""
        price_el = result.find("div", class_="price")
        price_text = price_el.text.strip() if price_el else ""

        # Parse rent
        price_match = re.search(r"\$([\d,]+)", price_text)
        rent = float(price_match.group(1).replace(",", "")) if price_match else None

        if rent is None:
            continue

        bedrooms = parse_bedrooms_from_text(title)
        bathrooms = parse_baths_from_text(title)
        address = extract_address(title)

        listings.append({
            "rent": rent,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft": None,
            "name": title[:60],
            "address": address,
            "city": "State College",
            "state": "PA",
            "has_parking": 0,
            "has_laundry": 0,
            "pets_allowed": 0,
            "has_gym": 0,
            "source": "craigslist.org",
            "url": detail_url,
            "date_scraped": str(date.today()),
        })

    return listings


def scrape_search():
    """Scrape all pages of Craigslist search results within the search radius."""
    print("Fetching Craigslist listings...")
    all_listings = []

    for page_num in range(MAX_PAGES):
        offset = page_num * RESULTS_PER_PAGE
        page_listings = scrape_search_page(offset)
        all_listings.extend(page_listings)

        if len(page_listings) == 0:
            break

        time.sleep(random.uniform(2, 4))

    print(f"  Total listings across {page_num + 1} page(s): {len(all_listings)}")
    return all_listings


def scrape_detail_pages(listings):
    """Visit each listing's detail page to fill in missing data."""
    print(f"\nScraping {len(listings)} detail pages for missing beds/baths/amenities...")

    for i, listing in enumerate(listings):
        if listing["bedrooms"] is not None and listing["bathrooms"] is not None:
            continue

        url = listing["url"]
        if not url:
            continue

        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code != 200:
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            body_text = soup.get_text(separator=" ", strip=True)

            # Try to get beds/baths from detail page if missing
            if listing["bedrooms"] is None:
                listing["bedrooms"] = parse_bedrooms_from_text(body_text)

            if listing["bathrooms"] is None:
                listing["bathrooms"] = parse_baths_from_text(body_text)

            # Check for amenities in the full listing text
            text_lower = body_text.lower()
            if any(w in text_lower for w in ["parking", "garage", "driveway"]):
                listing["has_parking"] = 1
            if any(w in text_lower for w in ["laundry", "washer", "dryer", "w/d"]):
                listing["has_laundry"] = 1
            if any(w in text_lower for w in ["pet", "dog", "cat", "pets ok"]):
                listing["pets_allowed"] = 1

            # Try to extract sqft
            sqft_match = re.search(r"(\d{3,4})\s*(?:sq\.?\s*ft|sqft|square feet)", text_lower)
            if sqft_match:
                listing["sqft"] = int(sqft_match.group(1))

            # Try to get address if missing
            if not listing["address"]:
                addr_el = soup.find("div", class_="mapaddress")
                if addr_el:
                    listing["address"] = addr_el.text.strip()

            slug = url.split("/")[-1][:20]
            print(f"  [{i+1}] {slug}... "
                  f"beds={listing['bedrooms']} baths={listing['bathrooms']} "
                  f"sqft={listing['sqft']}")

        except Exception:
            continue

        time.sleep(random.uniform(2, 4))

    return listings


def scrape_all():
    """Full Craigslist scraping pipeline."""
    print("Starting Craigslist scraper for State College, PA...")
    print("=" * 50)

    listings = scrape_search()
    listings = scrape_detail_pages(listings)

    print(f"\n{'=' * 50}")
    with_beds = sum(1 for l in listings if l["bedrooms"] is not None)
    with_baths = sum(1 for l in listings if l["bathrooms"] is not None)
    with_sqft = sum(1 for l in listings if l["sqft"] is not None)
    print(f"Total: {len(listings)} listings")
    print(f"With bedrooms: {with_beds}/{len(listings)}")
    print(f"With bathrooms: {with_baths}/{len(listings)}")
    print(f"With sqft: {with_sqft}/{len(listings)}")

    return listings


if __name__ == "__main__":
    init_db()
    listings = scrape_all()

    if listings:
        for listing in listings:
            upsert_listing(listing)
        print(f"\nUpserted {len(listings)} listings")

    all_data = get_all_listings()
    print(f"Database now has {len(all_data)} total listings")
