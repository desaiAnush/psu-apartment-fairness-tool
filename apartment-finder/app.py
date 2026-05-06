import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
import os

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "apartments_features.csv")

LANDMARKS = {
    "Old Main (campus center)": "old_main",
    "HUB-Robeson Center": "hub",
    "Westgate Building": "westgate",
}

DIST_COLUMNS = {
    "old_main": "dist_old_main",
    "hub": "dist_hub",
    "westgate": "dist_westgate",
}

# Same coordinates used in geocode.py to compute distance — kept in sync so the
# map pin lines up with the distances the model was trained on.
LANDMARK_COORDS = {
    "old_main": (40.7982, -77.8599),
    "hub": (40.7983, -77.8561),
    "westgate": (40.8032, -77.8637),
}


@st.cache_resource
def load_model(landmark_key):
    model_path = os.path.join(BASE_DIR, "models", f"rent_model_{landmark_key}.pkl")
    meta_path = os.path.join(BASE_DIR, "models", f"model_meta_{landmark_key}.pkl")
    return joblib.load(model_path), joblib.load(meta_path)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


df_full = load_data()

st.set_page_config(page_title="PSU Apartment Price Checker", layout="wide")

st.title("Penn State Apartment Price Fairness Tool")
st.markdown("Enter an apartment's details to see if the asking rent is fair based on the State College market.")

col_input, col_result = st.columns([1, 1.5])

with col_input:
    st.subheader("Apartment Details")

    landmark_label = st.selectbox(
        "Measure distance from",
        list(LANDMARKS.keys()),
        help="Pick the campus building closest to where you have classes"
    )
    landmark_key = LANDMARKS[landmark_label]

    bedrooms = st.selectbox("Bedrooms", [0, 1, 2, 3, 4, 5], index=2,
                            format_func=lambda x: "Studio" if x == 0 else f"{x} Bedroom")
    bathrooms = st.selectbox("Bathrooms", [1.0, 1.5, 2.0, 2.5, 3.0], index=0)
    distance = st.slider("Distance to campus (miles)", 0.1, 3.0, 1.0, 0.1)

    st.markdown("**Amenities**")
    a1, a2 = st.columns(2)
    has_parking = a1.checkbox("Parking")
    has_laundry = a1.checkbox("Laundry")
    pets_allowed = a2.checkbox("Pets allowed")
    has_gym = a2.checkbox("Gym / Fitness")

    st.markdown("**Property type**")
    prop_type = st.radio("Type", ["Apartment", "Complex", "House", "Condo"], horizontal=True)

    st.divider()
    asking_rent = st.number_input("Asking rent ($/month)", min_value=400, max_value=5000,
                                  value=1500, step=25)

# Load the model for the selected landmark
model, meta = load_model(landmark_key)
features = meta["features"]

# Filter data using the selected landmark's distance column
dist_col = DIST_COLUMNS[landmark_key]
df = df_full.dropna(subset=[dist_col]).copy()
df["distance_to_campus"] = df[dist_col]
df = df[df["distance_to_campus"] <= 3.0].copy()

input_data = {
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "distance_to_campus": distance,
    "distance_sq": distance ** 2,
    "has_parking": int(has_parking),
    "has_laundry": int(has_laundry),
    "pets_allowed": int(pets_allowed),
    "has_gym": int(has_gym),
    "amenity_count": int(has_parking) + int(has_laundry) + int(pets_allowed) + int(has_gym),
    "is_complex": 1 if prop_type == "Complex" else 0,
    "is_house": 1 if prop_type == "House" else 0,
    "is_condo": 1 if prop_type == "Condo" else 0,
    "bed_bath_interaction": bedrooms * bathrooms,
    "bed_distance": bedrooms * distance,
}

input_df = pd.DataFrame([input_data])
input_df = input_df[[f for f in features if f in input_df.columns]]

predicted_rent = model.predict(input_df)[0]
difference = asking_rent - predicted_rent
pct_diff = (difference / predicted_rent) * 100

with col_result:
    st.subheader("Verdict")

    if abs(pct_diff) <= 10:
        verdict = "Fair Price"
        color = "#2ecc71"
        emoji = "✅"
    elif pct_diff > 10:
        verdict = "Overpriced"
        color = "#e74c3c"
        emoji = "🔴"
    else:
        verdict = "Good Deal"
        color = "#3498db"
        emoji = "🟢"

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Fair Rent", f"${predicted_rent:,.0f}/mo")
    m2.metric("Asking Rent", f"${asking_rent:,.0f}/mo")
    m3.metric("Difference", f"${difference:+,.0f}", delta=f"{pct_diff:+.0f}%",
              delta_color="inverse")

    st.markdown(f"### {emoji} {verdict}")

    if pct_diff > 10:
        st.warning(f"This apartment appears **${difference:,.0f}/month overpriced** "
                   f"({pct_diff:.0f}% above fair market value).")
    elif pct_diff < -10:
        st.success(f"This apartment appears **${abs(difference):,.0f}/month below market** "
                   f"({abs(pct_diff):.0f}% under fair value). That's a good deal.")
    else:
        st.info("This rent is within the normal range for these features.")

    gauge_max = predicted_rent * 1.6
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=asking_rent,
        delta={"reference": predicted_rent, "valueformat": "$,.0f"},
        number={"prefix": "$", "valueformat": ",.0f"},
        title={"text": "Asking Rent vs Fair Value"},
        gauge={
            "axis": {"range": [predicted_rent * 0.5, gauge_max], "tickprefix": "$"},
            "bar": {"color": color},
            "steps": [
                {"range": [predicted_rent * 0.5, predicted_rent * 0.9], "color": "#d4efdf"},
                {"range": [predicted_rent * 0.9, predicted_rent * 1.1], "color": "#f9e79f"},
                {"range": [predicted_rent * 1.1, gauge_max], "color": "#fadbd8"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.8,
                "value": predicted_rent,
            },
        },
    ))
    fig_gauge.update_layout(height=420, margin=dict(t=60, b=80, l=40, r=40))
    st.plotly_chart(fig_gauge, use_container_width=True)

st.divider()

st.subheader("How does this compare to similar listings?")

similar = df[df["bedrooms"] == bedrooms].copy()

if len(similar) > 0:
    c1, c2 = st.columns(2)

    with c1:
        fig_hist = px.histogram(
            similar, x="rent", nbins=15,
            title=f"Rent Distribution for {bedrooms}-Bedroom ({len(similar)} listings)",
            labels={"rent": "Monthly Rent ($)"},
            color_discrete_sequence=["#3498db"],
        )
        fig_hist.add_vline(x=asking_rent, line_dash="dash", line_color="red",
                           annotation_text=f"Asking: ${asking_rent:,}")
        fig_hist.add_vline(x=predicted_rent, line_dash="dash", line_color="green",
                           annotation_text=f"Predicted: ${predicted_rent:,.0f}")
        fig_hist.update_layout(height=350, margin=dict(t=40, b=40))
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        fig_scatter = px.scatter(
            similar, x="distance_to_campus", y="rent",
            title=f"Rent vs Distance to {landmark_label.split('(')[0].strip()}",
            labels={"distance_to_campus": "Distance (miles)", "rent": "Rent ($)"},
            hover_data=["name"],
            color_discrete_sequence=["#3498db"],
        )
        fig_scatter.add_trace(go.Scatter(
            x=[distance], y=[asking_rent],
            mode="markers", marker=dict(size=14, color="red", symbol="star"),
            name="Your apartment",
        ))
        fig_scatter.update_layout(height=350, margin=dict(t=40, b=40))
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown(f"**Stats for {bedrooms}-bedroom apartments in State College:**")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Median Rent", f"${similar['rent'].median():,.0f}")
    s2.metric("Average Rent", f"${similar['rent'].mean():,.0f}")
    s3.metric("Lowest", f"${similar['rent'].min():,.0f}")
    s4.metric("Highest", f"${similar['rent'].max():,.0f}")

    percentile = (similar["rent"] < asking_rent).mean() * 100
    st.markdown(f"The asking rent of **${asking_rent:,}** is higher than **{percentile:.0f}%** "
                f"of {bedrooms}-bedroom listings in our database.")
else:
    st.info("No comparable listings found for this bedroom count.")

st.divider()

st.subheader("Map: where are these listings, and are they priced fairly?")

map_df = df.dropna(subset=["lat", "lon"]).copy()

show_bedroom_only = st.checkbox(
    f"Show only {'studio' if bedrooms == 0 else f'{bedrooms}-bedroom'} listings",
    value=False, key="map_bedroom_filter",
)
if show_bedroom_only:
    map_df = map_df[map_df["bedrooms"] == bedrooms]

if len(map_df) > 0:
    # Build the same engineered features used at inference time, but for
    # every listing at once, so we can color each pin by how it was actually priced.
    map_features = pd.DataFrame({
        "bedrooms": map_df["bedrooms"],
        "bathrooms": map_df["bathrooms"],
        "distance_to_campus": map_df["distance_to_campus"],
        "distance_sq": map_df["distance_to_campus"] ** 2,
        "has_parking": map_df["has_parking"],
        "has_laundry": map_df["has_laundry"],
        "pets_allowed": map_df["pets_allowed"],
        "has_gym": map_df["has_gym"],
        "amenity_count": (map_df["has_parking"] + map_df["has_laundry"]
                           + map_df["pets_allowed"] + map_df["has_gym"]),
        "is_complex": map_df["is_complex"] if "is_complex" in map_df.columns else 0,
        "is_house": map_df["is_house"] if "is_house" in map_df.columns else 0,
        "is_condo": map_df["is_condo"] if "is_condo" in map_df.columns else 0,
        "bed_bath_interaction": map_df["bedrooms"] * map_df["bathrooms"],
        "bed_distance": map_df["bedrooms"] * map_df["distance_to_campus"],
    })
    map_features = map_features[[f for f in features if f in map_features.columns]]

    map_df["predicted_rent"] = model.predict(map_features)
    map_df["pct_diff"] = (
        (map_df["rent"] - map_df["predicted_rent"]) / map_df["predicted_rent"] * 100
    )
    map_df["price_category"] = np.select(
        [map_df["pct_diff"] > 10, map_df["pct_diff"] < -10],
        ["Overpriced", "Good Deal"],
        default="Fair Price",
    )
    map_df["bed_label"] = map_df["bedrooms"].apply(
        lambda b: "Studio" if b == 0 else f"{int(b)} BR"
    )

    category_colors = {"Fair Price": "#2ecc71", "Overpriced": "#e74c3c", "Good Deal": "#3498db"}

    fig_map = px.scatter_map(
        map_df,
        lat="lat", lon="lon",
        color="price_category",
        color_discrete_map=category_colors,
        category_orders={"price_category": ["Fair Price", "Overpriced", "Good Deal"]},
        hover_name="name",
        hover_data={
            "rent": ":$,.0f",
            "predicted_rent": ":$,.0f",
            "bed_label": True,
            "address": True,
            "lat": False,
            "lon": False,
            "price_category": False,
        },
        zoom=13.5,
        center={"lat": LANDMARK_COORDS[landmark_key][0], "lon": LANDMARK_COORDS[landmark_key][1]},
        height=550,
    )
    fig_map.update_traces(marker=dict(size=12, opacity=0.85))

    # Pin the selected campus landmark so it's clear what "distance" is measured from
    lm_lat, lm_lon = LANDMARK_COORDS[landmark_key]
    fig_map.add_trace(go.Scattermap(
        lat=[lm_lat], lon=[lm_lon],
        mode="markers+text",
        marker=dict(size=16, color="#f1c40f"),
        text=[landmark_label.split("(")[0].strip()],
        textposition="top right",
        textfont=dict(size=13, color="black"),
        name="Campus landmark",
    ))

    fig_map.update_layout(
        map_style="carto-positron",
        margin=dict(t=10, b=0, l=0, r=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_map, use_container_width=True)

    cat_counts = map_df["price_category"].value_counts()
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Listings shown", len(map_df))
    mc2.metric("Fair Price", int(cat_counts.get("Fair Price", 0)))
    mc3.metric("Overpriced", int(cat_counts.get("Overpriced", 0)))
    mc4.metric("Good Deal", int(cat_counts.get("Good Deal", 0)))

    skipped = len(df) - len(df.dropna(subset=["lat", "lon"]))
    if skipped > 0:
        st.caption(f"{skipped} listing(s) omitted from the map — address couldn't be geocoded.")
else:
    st.info("No listings with location data match this filter.")

with st.expander("About this tool"):
    st.markdown(f"""
**Model:** {meta['model_name']}
**Distance measured from:** {landmark_label}
**Training data:** {len(df)} apartment listings from Rent.com, ApartmentGuide, ApartmentList, and Craigslist
**Features used:** {', '.join(features)}
**Performance:** CV R² = 0.46, MAE = $198

This tool predicts fair market rent based on apartment features and compares it to the asking price.
The distance is measured from your selected campus landmark — pick the building closest to your classes
for the most relevant prediction.

Predictions are estimates — always visit apartments in person and factor in details this model can't capture
(renovation quality, lease terms, utilities included, etc.).

Built by Anush Desai as a data science project at Penn State.
    """)
