"""Build the preprocessed street geometry cache used by the heatmap tab.

Run from the project root after replacing the inspection data or borough
boundaries: ``python -m visualizations.buildheatmapcache``.
"""

from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge

# Support both `python -m visualizations.buildheatmapcache` and running this
# file directly by absolute path from another working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.inspection_data import load_inspection_data
from visualizations.restaurant_map import prepare_data as prepare_restaurant_data


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BOUNDARY_PATH = DATA_DIR / "Borough_Boundaries_20261116.geojson"
STREET_CACHE = DATA_DIR / "nyc_street_centerlines.gpkg"
STREET_COUNT_CACHE = DATA_DIR / "nyc_street_counts_20261116.gpkg"
OUTPUT_CACHE = DATA_DIR / "nyc_street_heatmap_20261116.npz"
STREET_API = "https://data.cityofnewyork.us/resource/inkn-q76z.geojson"
STREET_PAGE_SIZE = 25000

COUNT_BINS = ((1, 1), (2, 3), (4, 7), (8, float("inf")))
SCORE_BINS = (
    (float("-inf"), 13),
    (13, 27),
    (27, 50),
    (50, float("inf")),
)


def _load_streets():
    """Load cached streets, using the existing assigned-count cache if present."""
    if STREET_COUNT_CACHE.is_file():
        streets = gpd.read_file(STREET_COUNT_CACHE)
        if streets.crs is None:
            streets = streets.set_crs("EPSG:3857")
        return streets.to_crs("EPSG:3857")
    if STREET_CACHE.is_file():
        streets = gpd.read_file(STREET_CACHE)
        if streets.crs is None:
            streets = streets.set_crs("EPSG:4326")
        return streets.to_crs("EPSG:3857")

    temp_path = STREET_CACHE.with_name(STREET_CACHE.stem + ".download.gpkg")
    if temp_path.exists():
        temp_path.unlink()
    offset = 0
    with requests.Session() as session:
        while True:
            print(f"Downloading NYC street centerlines ({offset:,} loaded)…")
            response = session.get(
                STREET_API,
                params={
                    "$select": "the_geom",
                    "$order": ":id",
                    "$limit": STREET_PAGE_SIZE,
                    "$offset": offset,
                },
                timeout=120,
            )
            response.raise_for_status()
            features = response.json().get("features", [])
            if not features:
                break
            batch = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
            batch = batch.loc[batch.geometry.notna()]
            if not batch.empty:
                batch.to_file(
                    temp_path,
                    driver="GPKG",
                    mode="a" if temp_path.exists() else "w",
                )
            offset += len(features)
            if len(features) < STREET_PAGE_SIZE:
                break
    if not temp_path.is_file():
        raise ValueError("The NYC street centerline service returned no lines.")
    temp_path.replace(STREET_CACHE)
    return gpd.read_file(STREET_CACHE).to_crs("EPSG:3857")


def _assign_restaurant_metrics(streets, inspection_data, city_shape):
    """Assign restaurant count and mean latest score to each nearest street."""
    map_data = prepare_restaurant_data(inspection_data)
    points = gpd.GeoDataFrame(
        {"score": map_data["score"].to_numpy()},
        geometry=gpd.points_from_xy(map_data["longitude"], map_data["latitude"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:3857")
    points = points.loc[points.geometry.within(city_shape)].copy()
    if streets.empty or points.empty:
        streets["restaurant_count"] = 0
        streets["average_score"] = np.nan
        return streets

    points_feet = points[["geometry", "score"]].to_crs("EPSG:2263").copy()
    points_feet["restaurant_id"] = np.arange(len(points_feet))
    streets_feet = streets[["geometry"]].to_crs("EPSG:2263")
    nearest = gpd.sjoin_nearest(
        points_feet,
        streets_feet,
        how="left",
        max_distance=500,
        distance_col="distance",
    )
    nearest = (
        nearest.dropna(subset=["index_right"])
        .sort_values(["restaurant_id", "distance", "index_right"])
        .drop_duplicates("restaurant_id")
    )
    metrics = nearest.groupby("index_right").agg(
        restaurant_count=("restaurant_id", "size"),
        average_score=("score", "mean"),
    )
    streets["restaurant_count"] = (
        metrics["restaurant_count"].reindex(streets.index).fillna(0).astype("int32")
    )
    streets["average_score"] = metrics["average_score"].reindex(streets.index)
    return streets


def _merge_paths(paths):
    if not paths:
        return []
    merged = linemerge(MultiLineString(paths))
    parts = (merged,) if isinstance(merged, LineString) else merged.geoms
    return [
        np.asarray(part.coords, dtype=np.float32)
        for part in parts
        if isinstance(part, LineString) and len(part.coords) > 1
    ]


def _store_paths(cache, key, paths):
    """Store ragged line coordinates as compact arrays without pickle data."""
    offsets = np.zeros(len(paths) + 1, dtype=np.int64)
    for index, path in enumerate(paths):
        offsets[index + 1] = offsets[index] + len(path)
    coordinates = (
        np.concatenate(paths).astype(np.float32, copy=False)
        if paths
        else np.empty((0, 2), dtype=np.float32)
    )
    cache[f"{key}_coordinates"] = coordinates
    cache[f"{key}_offsets"] = offsets


def build_heatmap_cache(inspection_data=None, output_path=OUTPUT_CACHE):
    """Perform all spatial operations and write map-ready line collections."""
    output_path = Path(output_path)
    boroughs = gpd.read_file(BOUNDARY_PATH)
    if boroughs.empty or boroughs.crs is None:
        raise ValueError("The borough boundary file must contain geometry and a CRS.")
    boroughs = boroughs.to_crs("EPSG:3857")
    city_shape = boroughs.geometry.union_all()
    streets = _load_streets()
    if inspection_data is None:
        inspection_data = load_inspection_data()
    # Always recompute these fields when the utility is invoked, so rerunning
    # it after source data changes refreshes both map metrics.
    streets = gpd.clip(streets, city_shape).reset_index(drop=True)
    streets = streets.loc[
        streets.geometry.geom_type.isin(("LineString", "MultiLineString"))
    ].copy()
    streets = _assign_restaurant_metrics(streets, inspection_data, city_shape)

    streets["geometry"] = streets.geometry.simplify(
        tolerance=8, preserve_topology=False
    )
    streets = streets.loc[~streets.geometry.is_empty]
    bounds = np.asarray(boroughs.total_bounds, dtype=np.float64)
    layers = {}
    for metric, bins, values in (
        ("count", COUNT_BINS, streets["restaurant_count"].to_numpy()),
        ("score", SCORE_BINS, streets["average_score"].to_numpy()),
    ):
        groups = [[] for _ in range(len(bins))]
        base = []
        for geometry, value in zip(streets.geometry, values):
            parts = (geometry,) if geometry.geom_type == "LineString" else geometry.geoms
            for part in parts:
                coords = np.asarray(part.coords, dtype=np.float32)
                if pd.isna(value):
                    if metric == "score":
                        base.append(coords)
                    elif value == 0:
                        base.append(coords)
                    continue
                if metric == "count" and value <= 0:
                    base.append(coords)
                    continue
                for bin_index, (low, high) in enumerate(bins):
                    matches = low <= value <= high if metric == "count" else low < value <= high
                    if matches:
                        groups[bin_index].append(coords)
                        break
        layers[f"{metric}_base"] = _merge_paths(base)
        for bin_index, group in enumerate(groups):
            layers[f"{metric}_{bin_index}"] = _merge_paths(group)

    boundary = city_shape.boundary
    boundary_parts = (boundary,) if boundary.geom_type == "LineString" else boundary.geoms
    layers["boundary"] = [np.asarray(part.coords, dtype=np.float32) for part in boundary_parts]
    arrays = {"map_bounds": bounds}
    for key, paths in layers.items():
        _store_paths(arrays, key, paths)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.stem + ".tmp.npz")
    np.savez(temp_path, **arrays)
    temp_path.replace(output_path)
    print(f"Wrote heatmap cache: {output_path}")
    return output_path


if __name__ == "__main__":
    build_heatmap_cache()
