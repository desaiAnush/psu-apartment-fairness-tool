"""Feature engineering pipeline for the apartment model.

This is where we turn raw scraped data into features the model can learn from.
Each function creates one or more new columns. The goal is to capture information
that's hiding in text fields (property type, neighborhood) and transform numeric
features into forms the model can use more effectively (log, interactions, bins).
"""

import pandas as pd
import numpy as np
import re
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
INPUT_CSV = os.path.join(DATA_DIR, "apartments_geocoded.csv")
OUTPUT_CSV = os.path.join(DATA_DIR, "apartments_features.csv")


def classify_property_type(row):
    """Infer property type from listing name and other fields.

    A 'house' rents differently than an 'apartment complex' even with the same
    bed count — houses tend to be older/cheaper, complexes have amenities baked
    into the price. This feature captures that.
    """
    name = str(row.get("name", "")).lower()
    address = str(row.get("address", "")).lower()

    if any(w in name for w in ["house", "home", "ranch", "single family"]):
        return "house"
    if any(w in name for w in ["townhome", "townhouse", "town home"]):
        return "townhouse"
    if any(w in name for w in ["condo"]):
        return "condo"
    if any(w in name for w in ["studio"]):
        return "apartment"

    # Known apartment complexes (multi-unit properties with branded names)
    complexes = [
        "vairo", "toftrees", "nittany garden", "briarwood", "tremont",
        "the bryn", "university terrace", "park crest", "south view",
        "villas at happy", "towneview", "graduate", "penny by allen",
        "college park", "ashworth", "marvin gardens", "bush arcade",
        "twin towers",
    ]
    if any(c in name for c in complexes):
        return "complex"

    # If the name is just an address (e.g. "309 W Beaver Ave"), it's likely
    # a smaller building or individual unit
    if re.match(r"^\d+\s+[A-Za-z]", name):
        return "apartment"

    return "apartment"


def add_property_type(df):
    """Add property_type as one-hot encoded columns."""
    df["property_type"] = df.apply(classify_property_type, axis=1)

    print(f"\nProperty type distribution:")
    for ptype, count in df["property_type"].value_counts().items():
        avg_rent = df[df["property_type"] == ptype]["rent"].mean()
        print(f"  {ptype:<12} n={count:>3} | avg rent ${avg_rent:,.0f}")

    # One-hot encode (drop 'apartment' as the reference category)
    dummies = pd.get_dummies(df["property_type"], prefix="is", dtype=int)
    if "is_apartment" in dummies.columns:
        dummies = dummies.drop(columns=["is_apartment"])
    df = pd.concat([df, dummies], axis=1)

    return df


def add_distance_features(df):
    """Create nonlinear distance features.

    Raw distance has a nonlinear relationship with rent — very close (<0.5mi)
    is cheap student housing, middle distance is moderate, far out can be
    expensive (newer complexes). Squared and binned distance help the model
    capture this.
    """
    # scatter plot of rent vs distance had a curve to it, not a straight line
    # squaring distance helped the model pick that up
    df["distance_sq"] = df["distance_to_campus"] ** 2
    df["near_campus"] = (df["distance_to_campus"] <= 0.5).astype(int)
    df["far_from_campus"] = (df["distance_to_campus"] >= 2.0).astype(int)

    return df


def add_interaction_features(df):
    """Interaction features that capture how features work together."""
    # bed × bath: a 3bd/2ba is nicer than 3bd/1ba
    df["bed_bath_interaction"] = df["bedrooms"] * df["bathrooms"]

    # bed × distance: large units far from campus behave differently
    # than large units near campus
    df["bed_distance"] = df["bedrooms"] * df["distance_to_campus"]

    # amenity score: total number of amenities (captures "niceness")
    df["amenity_count"] = (
        df["has_parking"] + df["has_laundry"] + df["pets_allowed"] + df["has_gym"]
    )

    return df


def remove_outliers(df):
    """Remove extreme rent values using IQR method."""
    Q1 = df["rent"].quantile(0.25)
    Q3 = df["rent"].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df["rent"] < lower) | (df["rent"] > upper)]
    if len(outliers) > 0:
        print(f"\nRemoving {len(outliers)} rent outliers (outside ${lower:.0f}-${upper:.0f}):")
        for _, row in outliers.iterrows():
            print(f"  {row['name'][:35]:<36} {row['bedrooms']:.0f}bd | ${row['rent']:,.0f}")
        df = df[(df["rent"] >= lower) & (df["rent"] <= upper)]

    return df


def run_pipeline():
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} listings")

    # Drop rows without distance
    before = len(df)
    df = df.dropna(subset=["distance_to_campus"])
    print(f"Dropped {before - len(df)} rows without geocoded distance")

    # Remove outliers
    df = remove_outliers(df)

    # Add engineered features
    print("\nEngineering features...")
    df = add_property_type(df)
    df = add_distance_features(df)
    df = add_interaction_features(df)

    # Select final columns for modeling
    feature_cols = [
        # Core
        "bedrooms", "bathrooms",
        # Location
        "distance_to_campus", "distance_sq", "near_campus", "far_from_campus",
        # Amenities
        "has_parking", "has_laundry", "pets_allowed", "has_gym", "amenity_count",
        # Property type
        "is_complex", "is_house", "is_townhouse", "is_condo",
        # Interactions
        "bed_bath_interaction", "bed_distance",
    ]

    # Only keep columns that exist (some property types might not appear)
    feature_cols = [c for c in feature_cols if c in df.columns]

    # Keep metadata columns for the app
    output_cols = ["rent", "name", "address", "source"] + feature_cols
    df_out = df[output_cols].copy()

    df_out.to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'='*60}")
    print(f"FEATURE ENGINEERING SUMMARY")
    print(f"{'='*60}")
    print(f"Rows: {len(df_out)}")
    print(f"Features ({len(feature_cols)}):")
    for col in feature_cols:
        unique = df_out[col].nunique()
        print(f"  {col:<25} unique={unique:<5} mean={df_out[col].mean():.2f}")
    print(f"\nSaved to {OUTPUT_CSV}")

    return df_out, feature_cols


if __name__ == "__main__":
    run_pipeline()
