"""Master script to run all scrapers and expand to nearby cities.

Runs each scraper source, then re-cleans the data and exports.
"""

import sys
import os
import time
import random

sys.path.append(os.path.join(os.path.dirname(__file__), "scrapers"))

from database import init_db, insert_listings, get_all_listings
from scrapers.rent_com import scrape_page, HEADERS
from scrapers.craigslist import scrape_all as scrape_craigslist


def scrape_rent_com_expanded():
    """Scrape Rent.com for State College + nearby cities."""
    cities = [
        ("State College", "https://www.rent.com/pennsylvania/state-college-apartments"),
        ("Bellefonte", "https://www.rent.com/pennsylvania/bellefonte-apartments"),
        ("Boalsburg", "https://www.rent.com/pennsylvania/boalsburg-apartments"),
        ("University Park", "https://www.rent.com/pennsylvania/university-park-apartments"),
    ]

    all_listings = []
    for city_name, base_url in cities:
        print(f"\n  {city_name}:")
        page = 1
        while page <= 5:
            if page == 1:
                url = base_url
            else:
                url = f"{base_url}/page-{page}"

            listings, has_next = scrape_page(url)
            all_listings.extend(listings)
            print(f"    Page {page}: {len(listings)} listings")

            if not has_next:
                break
            page += 1
            time.sleep(random.uniform(2, 4))

    return all_listings


def scrape_apartmentguide_expanded():
    """Scrape ApartmentGuide for State College + nearby cities."""
    from scrapers.apartmentguide import scrape_page as ag_scrape_page

    cities = [
        ("State College", "https://www.apartmentguide.com/apartments/Pennsylvania/State-College/"),
        ("Bellefonte", "https://www.apartmentguide.com/apartments/Pennsylvania/Bellefonte/"),
        ("Boalsburg", "https://www.apartmentguide.com/apartments/Pennsylvania/Boalsburg/"),
    ]

    all_listings = []
    for city_name, base_url in cities:
        print(f"\n  {city_name}:")
        page = 1
        while page <= 5:
            if page == 1:
                url = base_url
            else:
                url = f"{base_url}page-{page}/"

            listings, has_next = ag_scrape_page(url)
            all_listings.extend(listings)
            print(f"    Page {page}: {len(listings)} listings")

            if not has_next:
                break
            page += 1
            time.sleep(random.uniform(2, 4))

    return all_listings


if __name__ == "__main__":
    init_db()

    # 1. Rent.com expanded
    print("=" * 60)
    print("1. RENT.COM (State College + nearby)")
    print("=" * 60)
    rent_listings = scrape_rent_com_expanded()
    if rent_listings:
        insert_listings(rent_listings)

    # 2. ApartmentGuide expanded
    print("\n" + "=" * 60)
    print("2. APARTMENTGUIDE (State College + nearby)")
    print("=" * 60)
    ag_listings = scrape_apartmentguide_expanded()
    if ag_listings:
        insert_listings(ag_listings)

    # 3. ApartmentList (State College + Bellefonte + Boalsburg + University Park)
    print("\n" + "=" * 60)
    print("3. APARTMENTLIST (State College + nearby)")
    print("=" * 60)
    from scrapers.apartmentlist import scrape_all as scrape_al
    from database import upsert_listing
    al_listings = scrape_al()
    for l in al_listings:
        upsert_listing(l)
    print(f"Upserted {len(al_listings)} listings")

    # 4. Craigslist (10-mile radius search around State College, zip 16801 —
    # naturally sweeps in Bellefonte, Boalsburg, Pine Grove Mills, Lemont, etc.)
    print("\n" + "=" * 60)
    print("4. CRAIGSLIST (10mi radius around State College)")
    print("=" * 60)
    cl_listings = scrape_craigslist()
    for l in cl_listings:
        upsert_listing(l)
    print(f"Upserted {len(cl_listings)} listings")

    # Summary
    all_data = get_all_listings()
    print(f"\n{'=' * 60}")
    print(f"FINAL DATABASE SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total listings: {len(all_data)}")

    from collections import Counter
    sources = Counter(r["source"] for r in all_data)
    for source, count in sources.most_common():
        print(f"  {source}: {count}")
