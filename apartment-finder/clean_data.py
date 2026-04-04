"""Data cleaning pipeline for the apartment dataset.

Each cleaning step is a function that takes a DataFrame and returns a cleaned DataFrame.
This makes the pipeline transparent and easy to modify.
"""

import sqlite3
import pandas as pd
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "apartments.db")
CLEAN_CSV = os.path.join(os.path.dirname(__file__), "data", "apartments_clean.csv")


def load_raw():
    """Load raw data from SQLite."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM apartments", conn)
    conn.close()
    print(f"Loaded {len(df)} raw listings")
    return df


def fix_bad_bedrooms(df):
    """Remove listings with unrealistic bedroom counts (>5).
    These are parsing errors where the scraper grabbed a wrong number.
    """
    bad = df[df["bedrooms"] > 5]
    if len(bad) > 0:
        print(f"  Dropped {len(bad)} listings with >5 bedrooms (parsing errors)")
        for _, row in bad.iterrows():
            print(f"    - {row['name']} | {row['bedrooms']:.0f}bd | ${row['rent']:.0f}")
    return df[df["bedrooms"] <= 5].copy()


def fix_missing_bedrooms(df):
    """Drop listings where we don't know the bedroom count.
    Bedrooms is our strongest predictor — we can't use a row without it.
    """
    missing = df[df["bedrooms"].isnull()]
    if len(missing) > 0:
        print(f"  Dropped {len(missing)} listings with no bedroom count")
    return df[df["bedrooms"].notna()].copy()


def fix_per_person_pricing(df):
    """Convert per-person student housing to total unit price.
    Heuristic: if rent < $700 AND bedrooms >= 3, it's likely per-person.
    Multiply rent by bedroom count to estimate total unit cost.
    """
    # didn't realize this was an issue until I saw a "4 bedroom, $425/mo" listing
    # no 4br in state college costs $425 total. that's per person pricing
    mask = (df["rent"] < 700) & (df["bedrooms"] >= 3)
    affected = df[mask]
    if len(affected) > 0:
        print(f"  Converted {len(affected)} per-person prices to total unit price:")
        for idx, row in affected.iterrows():
            old_rent = row["rent"]
            new_rent = old_rent * row["bedrooms"]
            df.loc[idx, "rent"] = new_rent
            print(f"    - {row['name']} | {row['bedrooms']:.0f}bd | ${old_rent:.0f}/person → ${new_rent:.0f}/unit")
    return df


def remove_cross_source_duplicates(df):
    """When the same property+bedroom combo appears in multiple sources,
    keep the one with the most complete data (most non-null fields).
    """
    before = len(df)

    # Create a grouping key: property name + bedroom count
    df["_group_key"] = df["name"].str.lower().str.strip() + "_" + df["bedrooms"].astype(str)

    # Count non-null fields per row (excluding metadata columns)
    data_cols = ["rent", "bedrooms", "bathrooms", "sqft", "has_parking",
                 "has_laundry", "pets_allowed", "has_gym"]
    df["_completeness"] = df[data_cols].notna().sum(axis=1)

    # Within each group, keep the most complete row
    df = df.sort_values("_completeness", ascending=False).drop_duplicates(
        subset="_group_key", keep="first"
    )

    df = df.drop(columns=["_group_key", "_completeness"])
    removed = before - len(df)
    if removed > 0:
        print(f"  Removed {removed} cross-source duplicates")
    return df.copy()


def handle_missing_features(df):
    """Deal with missing sqft and bathrooms.

    sqft: 88% missing — too sparse. Drop the column entirely.
           We'll rely on bedrooms + amenities to predict rent.

    bathrooms: ~48% missing — impute using the typical ratio for State College:
               Studios/1bd → 1 bath, 2bd → 1 bath, 3bd → 1.5 bath, 4bd+ → 2 bath
    """
    # Drop sqft - only 12% of listings had it, not worth keeping
    df = df.drop(columns=["sqft"])
    print("  Dropped 'sqft' column (88% missing — too sparse to use)")

    # Impute bathrooms
    bath_defaults = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.5, 4: 2.0, 5: 2.0}
    missing_bath = df["bathrooms"].isnull().sum()
    for idx, row in df[df["bathrooms"].isnull()].iterrows():
        beds = row["bedrooms"]
        df.loc[idx, "bathrooms"] = bath_defaults.get(beds, 1.0)
    print(f"  Imputed {missing_bath} missing bathroom values using bedroom-based defaults")

    return df


def clean_dtypes(df):
    """Ensure correct data types for modeling."""
    df["bedrooms"] = df["bedrooms"].astype(int)
    df["bathrooms"] = df["bathrooms"].astype(float)
    df["rent"] = df["rent"].astype(float)
    for col in ["has_parking", "has_laundry", "pets_allowed", "has_gym"]:
        df[col] = df[col].astype(int)
    return df


def run_pipeline():
    """Run the full cleaning pipeline."""
    print("=" * 60)
    print("DATA CLEANING PIPELINE")
    print("=" * 60)

    df = load_raw()

    print("\nStep 1: Fix bad bedroom counts")
    df = fix_bad_bedrooms(df)

    print("\nStep 2: Fix missing bedrooms")
    df = fix_missing_bedrooms(df)

    print("\nStep 3: Convert per-person pricing")
    df = fix_per_person_pricing(df)

    print("\nStep 4: Remove cross-source duplicates")
    df = remove_cross_source_duplicates(df)

    print("\nStep 5: Handle missing features")
    df = handle_missing_features(df)

    print("\nStep 6: Clean data types")
    df = clean_dtypes(df)

    # Drop metadata columns not needed for modeling
    model_cols = ["rent", "bedrooms", "bathrooms", "name", "address",
                  "has_parking", "has_laundry", "pets_allowed", "has_gym", "source"]
    df = df[model_cols]

    # Save
    df.to_csv(CLEAN_CSV, index=False)

    print(f"\n{'=' * 60}")
    print(f"CLEAN DATA SUMMARY")
    print(f"{'=' * 60}")
    print(f"Rows: {len(df)} (was 104)")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"\nRent stats:")
    print(f"  Mean:   ${df['rent'].mean():,.0f}")
    print(f"  Median: ${df['rent'].median():,.0f}")
    print(f"  Std:    ${df['rent'].std():,.0f}")
    print(f"  Range:  ${df['rent'].min():,.0f} - ${df['rent'].max():,.0f}")
    print(f"\nBedroom breakdown:")
    for beds in sorted(df["bedrooms"].unique()):
        subset = df[df["bedrooms"] == beds]
        print(f"  {beds}bd: {len(subset):>3} listings | median ${subset['rent'].median():,.0f}")
    print(f"\nSaved to {CLEAN_CSV}")

    return df


if __name__ == "__main__":
    df = run_pipeline()
