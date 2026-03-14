import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "apartments.db")


def get_connection():
    """Return a connection to the SQLite database, creating it if needed."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the apartments table if it doesn't exist."""
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS apartments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,

            -- Core features for the regression model
            rent REAL,
            bedrooms INTEGER,
            bathrooms REAL,
            sqft INTEGER,

            -- Location
            name TEXT,
            address TEXT,
            city TEXT DEFAULT 'State College',
            state TEXT DEFAULT 'PA',

            -- Amenities (stored as 1/0 flags for easy model input)
            has_parking INTEGER,
            has_laundry INTEGER,
            pets_allowed INTEGER,
            has_gym INTEGER,

            -- Metadata
            source TEXT,
            url TEXT UNIQUE,
            date_scraped TEXT
        )
    """)
    conn.commit()
    conn.close()
    print(f"Database ready at {DB_PATH}")


def insert_listing(listing):
    """Insert a single listing dict into the database.
    Skips duplicates based on URL (UNIQUE constraint).
    Returns True if inserted, False if duplicate.
    """
    conn = get_connection()
    try:
        conn.execute("""
            INSERT INTO apartments (
                rent, bedrooms, bathrooms, sqft,
                name, address, city, state,
                has_parking, has_laundry, pets_allowed, has_gym,
                source, url, date_scraped
            ) VALUES (
                :rent, :bedrooms, :bathrooms, :sqft,
                :name, :address, :city, :state,
                :has_parking, :has_laundry, :pets_allowed, :has_gym,
                :source, :url, :date_scraped
            )
        """, listing)
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def insert_listings(listings):
    """Insert multiple listings. Returns count of new insertions."""
    inserted = sum(1 for listing in listings if insert_listing(listing))
    print(f"Inserted {inserted} new listings ({len(listings) - inserted} duplicates skipped)")
    return inserted


def upsert_listing(listing):
    """Insert or update a listing. If the URL already exists, update the row with new data.
    This is how detail scraping enriches rows that search scraping created.
    """
    conn = get_connection()
    conn.execute("""
        INSERT INTO apartments (
            rent, bedrooms, bathrooms, sqft,
            name, address, city, state,
            has_parking, has_laundry, pets_allowed, has_gym,
            source, url, date_scraped
        ) VALUES (
            :rent, :bedrooms, :bathrooms, :sqft,
            :name, :address, :city, :state,
            :has_parking, :has_laundry, :pets_allowed, :has_gym,
            :source, :url, :date_scraped
        )
        ON CONFLICT(url) DO UPDATE SET
            rent = :rent,
            bedrooms = :bedrooms,
            bathrooms = COALESCE(:bathrooms, bathrooms),
            sqft = COALESCE(:sqft, sqft),
            has_parking = :has_parking,
            has_laundry = :has_laundry,
            pets_allowed = :pets_allowed,
            has_gym = :has_gym,
            date_scraped = :date_scraped
    """, listing)
    conn.commit()
    conn.close()


def get_all_listings():
    """Return all listings as a list of dicts."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM apartments").fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_unique_property_urls():
    """Return unique base property URLs (without #bd suffixes) for detail scraping."""
    conn = get_connection()
    rows = conn.execute("SELECT DISTINCT url FROM apartments").fetchall()
    conn.close()
    urls = set()
    for row in rows:
        base_url = row["url"].split("#")[0]
        urls.add(base_url)
    return list(urls)


if __name__ == "__main__":
    init_db()
