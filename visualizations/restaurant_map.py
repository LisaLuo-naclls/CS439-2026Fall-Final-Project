"""Interactive NYC restaurant inspection bubble map.

Run from the repository root:
    python -m pip install pandas numpy geopandas matplotlib PyQt6
    python visualizations/restaurant_map.py

Reads data/all_inspections.csv, or automatically joins its .part1/.part2
files, and data/Borough_Boundaries_20261116.geojson.
Choose a borough and cuisine, then adjust the maximum inspection score.
Release the slider to apply it. The rightmost "All scores" position includes
restaurants with missing scores. Higher scores mean more penalty points.
Hover near a bubble to see its name, cuisine, inspection date, and full score.
"""

import io
from math import ceil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "all_inspections.csv"
BOUNDARY_PATH = DATA_DIR / "Borough_Boundaries_20261116.geojson"


def load_map_data(csv_path=CSV_PATH):
    csv_path = Path(csv_path)
    if csv_path.is_file():
        source = csv_path
    else:
        part1 = csv_path.with_name(csv_path.name + ".part1")
        part2 = csv_path.with_name(csv_path.name + ".part2")
        if not (part1.is_file() and part2.is_file()):
            raise FileNotFoundError(
                f"Expected {csv_path} or both {part1.name} and {part2.name}."
            )
        # Join raw bytes because a split may fall in the middle of a CSV row.
        source = io.BytesIO(part1.read_bytes() + part2.read_bytes())
    data = pd.read_csv(source, dtype={"CAMIS": "string"}, low_memory=False)
    required = {
        "CAMIS", "BORO", "DBA", "CUISINE DESCRIPTION",
        "INSPECTION DATE", "Latitude", "Longitude", "SCORE",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    data["CAMIS"] = data["CAMIS"].str.strip()
    data["BORO"] = data["BORO"].astype("string").str.strip()
    data["inspection_date"] = pd.to_datetime(
        data["INSPECTION DATE"], format="mixed", errors="coerce"
    )
    has_id = data["CAMIS"].fillna("").ne("")
    valid_date = data["inspection_date"].ge(pd.Timestamp("2010-07-27"))
    placeholder = data["inspection_date"].eq(pd.Timestamp("1900-01-01"))
    eligible = data.loc[has_id & valid_date & ~placeholder].copy()
    # print("Rows excluded by ID or date:", len(data) - len(eligible))

    # Select the latest date before handling missing scores to avoid using older checks.
    latest_date = eligible.groupby("CAMIS")["inspection_date"].transform("max")
    latest_rows = eligible.loc[eligible["inspection_date"].eq(latest_date)].copy()
    latest_rows["longitude"] = pd.to_numeric(latest_rows["Longitude"], errors="coerce")
    latest_rows["latitude"] = pd.to_numeric(latest_rows["Latitude"], errors="coerce")

    lon = latest_rows["longitude"]
    lat = latest_rows["latitude"]
    has_coordinates = lon.notna() & lat.notna()
    in_world_bounds = lon.between(-180, 180) & lat.between(-90, 90)
    is_zero_pair = lon.eq(0) & lat.eq(0)
    latest_rows["valid_coordinates"] = has_coordinates & in_world_bounds & ~is_zero_pair

    score = pd.to_numeric(latest_rows["SCORE"], errors="coerce")
    latest_rows["score"] = score.where(score.ge(0) & score.lt(float("inf")))
    latest_rows["has_score"] = latest_rows["score"].notna()

    # Within the latest date, prefer usable coordinates, then a valid score.
    # If those checks tie, keep the first row in the CSV.
    restaurants = latest_rows.sort_values(
        ["valid_coordinates", "has_score"], ascending=False
    ).drop_duplicates("CAMIS")
    map_data = restaurants.loc[restaurants["valid_coordinates"]].copy()

    # print("Restaurants selected:", len(restaurants))
    # print("Restaurants excluded by coordinates:", len(restaurants) - len(map_data))
    # print("Restaurants with valid coordinates:", len(map_data))
    # print("Plottable restaurants without a valid score:", map_data["score"].isna().sum())
    if map_data.empty:
        raise ValueError("No restaurants with valid coordinates to plot.")
    return map_data


def score_to_area(score):
    # Scatter sizes are areas in points squared; scores above 50 share the maximum.
    return 3 + 17 * min(score, 50) / 50


def draw_restaurant_map(ax, map_data, boroughs):
    west, south, east, north = boroughs.total_bounds
    within_bounds = (
        map_data["longitude"].between(west, east)
        & map_data["latitude"].between(south, north)
    )
    # print("Restaurants outside borough map extent:", (~within_bounds).sum())
    visible = map_data.loc[within_bounds]
    boroughs.plot(
        ax=ax, facecolor="#eeeeee", edgecolor="#777777", linewidth=0.6, zorder=1
    )
    ax.set_xlim(ax.get_xlim())
    ax.set_ylim(ax.get_ylim())
    if visible.empty:
        ax.text(
            0.5, 0.5, "No restaurants match the selected filters",
            transform=ax.transAxes, ha="center", va="center", zorder=5,
        )
    scored = visible.loc[visible["score"].notna()]
    unscored = visible.loc[visible["score"].isna()]
    bubble_color = "#236a9c"
    missing_color = "#666666"
    scored_plot = ax.scatter(
        scored["longitude"], scored["latitude"],
        s=scored["score"].map(score_to_area), color=bubble_color,
        alpha=0.45, linewidths=0, zorder=3,
    )
    unscored_plot = ax.scatter(
        unscored["longitude"], unscored["latitude"],
        s=4, color=missing_color, alpha=0.55, linewidths=0, zorder=4,
    )

    handles = [
        ax.scatter([], [], s=score_to_area(score), color=bubble_color,
                   linewidths=0, label=label)
        for score, label in [(0, "0"), (25, "25"), (50, "50+")]
    ]
    if not unscored.empty:
        handles.append(ax.scatter(
            [], [], s=4, color=missing_color, linewidths=0, label="Score unavailable"
        ))
    ax.legend(handles=handles, title="Inspection penalty points", loc="upper left")
    ax.set(xlabel="Longitude", ylabel="Latitude", title="NYC Restaurant Inspection Scores")

    return RestaurantHover(ax, visible)


class RestaurantHover:
    """Reuse one tooltip and cache the static map between selections."""

    def __init__(self, ax, rows):
        self.ax = ax
        self.canvas = ax.figure.canvas
        self.rows = rows.reset_index(drop=True)
        self.coordinates = self.rows[["longitude", "latitude"]].to_numpy()
        self.pixels = np.empty((0, 2))
        self.background = None
        self.selected = None
        self.annotation = ax.annotate(
            "", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
            bbox=dict(boxstyle="round", facecolor="#cedcf3", alpha=0.85),
            arrowprops=dict(arrowstyle="->"), zorder=10,
            visible=False, animated=self.canvas.supports_blit,
        )
        self.annotation.set_in_layout(False)
        self.connections = [
            self.canvas.mpl_connect("draw_event", self.on_draw),
            self.canvas.mpl_connect("motion_notify_event", self.on_motion),
            self.canvas.mpl_connect("figure_leave_event", self.hide),
            self.canvas.mpl_connect("resize_event", self.on_resize),
        ]

    def on_draw(self, event):
        # A full draw refreshes screen coordinates and the background without the tooltip.
        self.pixels = self.ax.transData.transform(self.coordinates)
        if self.canvas.supports_blit:
            self.background = self.canvas.copy_from_bbox(self.ax.figure.bbox)
            if self.annotation.get_visible():
                self.ax.draw_artist(self.annotation)
                self.canvas.blit(self.ax.figure.bbox)

    def on_resize(self, event):
        self.background = None
        self.hide()

    def repaint(self):
        # Restore the cached map and redraw only the tooltip when blitting is available.
        if self.canvas.supports_blit and self.background is not None:
            self.canvas.restore_region(self.background)
            if self.annotation.get_visible():
                self.ax.draw_artist(self.annotation)
            self.canvas.blit(self.ax.figure.bbox)
        else:
            self.canvas.draw_idle()

    def hide(self, event=None):
        if self.annotation.get_visible():
            self.selected = None
            self.annotation.set_visible(False)
            self.repaint()

    def on_motion(self, event):
        if event.inaxes is not self.ax or event.button is not None or not len(self.pixels):
            self.hide()
            return
        # Vectorized screen-distance lookup avoids testing thousands of marker paths.
        delta = self.pixels - (event.x, event.y)
        distances = np.einsum("ij,ij->i", delta, delta)
        index = int(distances.argmin())
        if distances[index] > (6 * self.ax.figure.dpi / 72) ** 2:
            self.hide()
            return
        if index == self.selected:
            return
        self.selected = index
        restaurant = self.rows.iloc[index]
        name = restaurant.get("DBA")
        cuisine = restaurant.get("CUISINE DESCRIPTION")
        name = str(name).strip() if pd.notna(name) else ""
        cuisine = str(cuisine).strip() if pd.notna(cuisine) else ""
        score = restaurant["score"]
        score_text = f"Inspection score: {score:g}" if pd.notna(score) else "Score unavailable"
        self.annotation.xy = self.coordinates[index]
        # Place the tooltip towards the centre to keep it inside the canvas.
        right = event.x > self.ax.bbox.x0 + self.ax.bbox.width / 2
        upper = event.y > self.ax.bbox.y0 + self.ax.bbox.height / 2
        self.annotation.set_position((-12 if right else 12, -12 if upper else 12))
        self.annotation.set_ha("right" if right else "left")
        self.annotation.set_va("top" if upper else "bottom")
        date = restaurant["inspection_date"].strftime("%Y-%m-%d")
        self.annotation.set_text(
            f"{name or 'Restaurant name unavailable'}\n"
            f"Cuisine: {cuisine or 'Unavailable'}\n"
            f"Inspection date: {date}\n{score_text}"
        )
        self.annotation.set_visible(True)
        self.repaint()

    def remove(self):
        for connection in self.connections:
            self.canvas.mpl_disconnect(connection)
        self.annotation.remove()
        self.background = None


def create_restaurant_map_widget(map_data, boroughs):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(12, 10, 12, 12)
    layout.setSpacing(8)
    dropdown = QComboBox()
    dropdown.addItem("All boroughs", None)
    for borough in ("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"):
        dropdown.addItem(borough, borough)
    cuisine_names = map_data["CUISINE DESCRIPTION"].astype("string").str.strip()
    cuisine_dropdown = QComboBox()
    cuisine_dropdown.addItem("All cuisines", None)
    for cuisine in sorted(cuisine_names.dropna().unique(), key=str.casefold):
        if cuisine:
            cuisine_dropdown.addItem(cuisine, cuisine)

    filters = QHBoxLayout()
    filters.addWidget(QLabel("Borough"))
    filters.addWidget(dropdown)
    filters.addSpacing(12)
    filters.addWidget(QLabel("Cuisine"))
    filters.addWidget(cuisine_dropdown)
    filters.addStretch()
    layout.addLayout(filters)

    scores = map_data["score"].dropna()
    # Reserve one extra slider position for all scores, including missing values.
    all_scores = ceil(scores.max()) + 1 if not scores.empty else 0
    score_slider = QSlider(Qt.Orientation.Horizontal)
    score_slider.setMaximumWidth(360)
    score_slider.setRange(0, all_scores)
    score_slider.setValue(all_scores)
    score_slider.setEnabled(not scores.empty)
    score_slider.setTracking(False)
    score_label = QLabel()
    score_label.setMinimumWidth(80)

    def show_score_limit(value):
        score_label.setText("All scores" if value == all_scores else f"≤ {value}")

    score_row = QHBoxLayout()
    score_row.addWidget(QLabel("Maximum inspection score"))
    score_row.addWidget(score_slider, 1)
    score_row.addWidget(score_label)
    score_row.addStretch(2)
    layout.addLayout(score_row)

    figure = Figure(layout="tight")
    canvas = FigureCanvasQTAgg(figure)
    layout.addWidget(canvas, 1)
    ax = figure.subplots()
    borough_names = map_data["BORO"].str.casefold()
    cursor = None

    def update_map():
        nonlocal cursor
        borough = dropdown.currentData()
        cuisine = cuisine_dropdown.currentData()
        score_limit = score_slider.value()
        show_score_limit(score_limit)
        matches = pd.Series(True, index=map_data.index)
        if borough is not None:
            matches &= borough_names.eq(borough.casefold()).fillna(False)
        if cuisine is not None:
            matches &= cuisine_names.eq(cuisine).fillna(False)
        if score_limit != all_scores:
            matches &= map_data["score"].le(score_limit).fillna(False)
        # Disconnect the previous hover handler before replacing the plotted points.
        if cursor is not None:
            cursor.remove()
        ax.clear()
        cursor = draw_restaurant_map(ax, map_data.loc[matches], boroughs)
        canvas.draw_idle()

    dropdown.currentIndexChanged.connect(update_map)
    cuisine_dropdown.currentIndexChanged.connect(update_map)
    score_slider.sliderMoved.connect(show_score_limit)
    score_slider.valueChanged.connect(update_map)
    update_map()
    return widget


def main():
    from PyQt6.QtWidgets import QApplication

    if not BOUNDARY_PATH.is_file():
        raise FileNotFoundError(
            f"Download the NYC Borough Boundaries GeoJSON and save it as {BOUNDARY_PATH}"
        )
    boroughs = gpd.read_file(BOUNDARY_PATH)
    if boroughs.empty or boroughs.crs is None:
        raise ValueError("The borough boundary file must contain geometry and a CRS.")
    boroughs = boroughs.to_crs("EPSG:4326")

    map_data = load_map_data(CSV_PATH)
    app = QApplication([])
    widget = create_restaurant_map_widget(map_data, boroughs)
    widget.setWindowTitle("NYC Restaurant Inspection Scores")
    widget.resize(900, 750)
    widget.show()
    app.exec()


if __name__ == "__main__":
    main()
