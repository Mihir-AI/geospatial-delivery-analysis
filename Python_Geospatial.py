import os
import time
import logging
from typing import Optional

import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import requests
import matplotlib.pyplot as plt
import folium


# -----------------------------
# Configuration
# -----------------------------

INPUT_CSV = "data/addresses.csv"
OUTPUT_GEOCODED_CSV = "output/addresses_geocoded.csv"
OUTPUT_STATS_TXT = "output/kpi_summary.txt"
OUTPUT_STATIC_PLOT = "output/delivery_scatter.png"
OUTPUT_FOLIUM_MAP = "output/delivery_map.html"

GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s"
)


# -----------------------------
# Helper functions
# -----------------------------

def load_data(path: str) -> pd.DataFrame:
    logging.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    logging.info(f"Loaded {len(df)} rows")
    return df


def clean_addresses(df: pd.DataFrame) -> pd.DataFrame:
    logging.info("Cleaning and normalizing address fields")

    # Trim whitespace
    for col in ["address", "city", "country"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Drop rows without any address information
    df = df.dropna(subset=["address"])

    # Drop exact duplicate rows
    df = df.drop_duplicates()

    logging.info(f"Data after cleaning: {len(df)} rows")
    return df


def geocode_address(address: str, city: str, country: str) -> Optional[tuple]:
    """
    Geocode a single address using Google Maps Geocoding API.

    Returns:
        (lat, lng) or None if geocoding fails.
    """
    if not GOOGLE_MAPS_API_KEY:
        logging.warning("GOOGLE_MAPS_API_KEY is not set. Skipping geocoding.")
        return None

    full_address = ", ".join([part for part in [address, city, country] if part])
    url = "https://maps.googleapis.com/maps/api/geocode/json"
    params = {
        "address": full_address,
        "key": GOOGLE_MAPS_API_KEY
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "OK" or not data.get("results"):
            logging.warning(f"Geocoding failed for address: {full_address}")
            return None

        location = data["results"][0]["geometry"]["location"]
        return location["lat"], location["lng"]

    except Exception as e:
        logging.error(f"Error while geocoding {full_address}: {e}")
        return None


def geocode_missing_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Geocode rows where latitude or longitude is missing.
    """
    if "latitude" not in df.columns:
        df["latitude"] = None
    if "longitude" not in df.columns:
        df["longitude"] = None

    missing_mask = df["latitude"].isna() | df["longitude"].isna()
    rows_to_geocode = df[missing_mask]

    logging.info(f"Rows with missing coordinates: {len(rows_to_geocode)}")

    if rows_to_geocode.empty or not GOOGLE_MAPS_API_KEY:
        logging.info("No geocoding performed (empty or missing API key).")
        return df

    for idx, row in rows_to_geocode.iterrows():
        lat_lng = geocode_address(
            row.get("address", ""),
            row.get("city", ""),
            row.get("country", "")
        )
        if lat_lng:
            lat, lng = lat_lng
            df.at[idx, "latitude"] = lat
            df.at[idx, "longitude"] = lng
            logging.info(f"Geocoded row {idx}: ({lat}, {lng})")
        else:
            logging.info(f"Could not geocode row {idx}")

        # Be polite with API limits
        time.sleep(0.1)

    return df


def to_geodataframe(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    Convert DataFrame with latitude/longitude to GeoDataFrame.
    """
    logging.info("Converting DataFrame to GeoDataFrame")

    df_valid = df.dropna(subset=["latitude", "longitude"])
    geometry = [Point(xy) for xy in zip(df_valid["longitude"], df_valid["latitude"])]

    gdf = gpd.GeoDataFrame(df_valid, geometry=geometry, crs="EPSG:4326")
    logging.info(f"GeoDataFrame has {len(gdf)} valid points")

    return gdf


def compute_kpis(df: pd.DataFrame) -> dict:
    """
    Compute simple geospatial + delivery KPIs.
    """
    logging.info("Computing KPIs")

    total_rows = len(df)
    geocoded_rows = df["latitude"].notna().sum()
    geocode_success_rate = geocoded_rows / total_rows if total_rows else 0

    delivered_col = "delivered"
    if delivered_col in df.columns:
        # Assume 1 = delivered, 0 = not delivered
        total_deliveries = df[delivered_col].notna().sum()
        successful_deliveries = df[df[delivered_col] == 1].shape[0]
        delivery_success_rate = (
            successful_deliveries / total_deliveries if total_deliveries else 0
        )
    else:
        total_deliveries = 0
        successful_deliveries = 0
        delivery_success_rate = 0

    unique_cities = df["city"].nunique() if "city" in df.columns else 0

    kpis = {
        "total_rows": total_rows,
        "geocoded_rows": geocoded_rows,
        "geocode_success_rate": round(geocode_success_rate, 3),
        "total_deliveries": total_deliveries,
        "successful_deliveries": successful_deliveries,
        "delivery_success_rate": round(delivery_success_rate, 3),
        "unique_cities": unique_cities,
    }

    for k, v in kpis.items():
        logging.info(f"KPI - {k}: {v}")

    return kpis


def save_kpis_to_file(kpis: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logging.info(f"Saving KPIs to {path}")
    with open(path, "w", encoding="utf-8") as f:
        for k, v in kpis.items():
            f.write(f"{k}: {v}\n")


def create_static_scatter_plot(gdf: gpd.GeoDataFrame, path: str) -> None:
    """
    Create a simple scatter plot of delivery points.
    """
    if gdf.empty:
        logging.info("No data to plot.")
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)
    logging.info(f"Creating static scatter plot: {path}")

    fig, ax = plt.subplots(figsize=(8, 6))
    gdf.plot(ax=ax, markersize=10)
    ax.set_title("Delivery Locations")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def create_folium_map(gdf: gpd.GeoDataFrame, path: str) -> None:
    """
    Create an interactive map of delivery points using Folium.
    """
    if gdf.empty:
        logging.info("No data to map.")
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)
    logging.info(f"Creating interactive Folium map: {path}")

    # Center map on mean coordinates
    mean_lat = gdf["latitude"].mean()
    mean_lng = gdf["longitude"].mean()

    m = folium.Map(location=[mean_lat, mean_lng], zoom_start=5)

    for _, row in gdf.iterrows():
        popup_parts = []
        if "order_id" in row:
            popup_parts.append(f"Order ID: {row['order_id']}")
        if "city" in row:
            popup_parts.append(f"City: {row['city']}")
        if "delivered" in row:
            popup_parts.append(f"Delivered: {row['delivered']}")

        popup_text = "<br>".join(popup_parts) if popup_parts else None

        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=popup_text
        ).add_to(m)

    m.save(path)


# -----------------------------
# Main pipeline
# -----------------------------

def main():
    # 1. Load
    df = load_data(INPUT_CSV)

    # 2. Clean
    df = clean_addresses(df)

    # 3. Geocode missing coordinates
    df = geocode_missing_coordinates(df)

    # 4. Save geocoded data
    os.makedirs(os.path.dirname(OUTPUT_GEOCODED_CSV), exist_ok=True)
    df.to_csv(OUTPUT_GEOCODED_CSV, index=False)
    logging.info(f"Saved geocoded data to {OUTPUT_GEOCODED_CSV}")

    # 5. Convert to GeoDataFrame
    gdf = to_geodataframe(df)

    # 6. Compute KPIs
    kpis = compute_kpis(df)
    save_kpis_to_file(kpis, OUTPUT_STATS_TXT)

    # 7. Visualizations
    create_static_scatter_plot(gdf, OUTPUT_STATIC_PLOT)
    create_folium_map(gdf, OUTPUT_FOLIUM_MAP)

    logging.info("Geospatial analysis pipeline completed successfully.")



