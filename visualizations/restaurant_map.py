"""Interactive NYC restaurant inspection bubble map.

Run from the repository root:
    python -m pip install pandas numpy geopandas matplotlib
    python visualizations/restaurant_map.py

Reads data/all_inspections.csv, or automatically joins its .part1/.part2
files, and data/Borough_Boundaries_20261116.geojson.
Choose a borough and cuisine, then adjust the maximum inspection score.
Release the slider to apply it. The rightmost "All scores" position includes
restaurants with missing scores. Half the slider covers scores 0-20.
Large views show borough counts for the current filters; zoom into a small
area to see individual restaurants.
Higher scores mean more penalty points.
Hover near a bubble to see its name, cuisine, inspection date, and full score.
Scroll over the map to zoom around the pointer; drag with the left button
to pan. Use Reset view to restore the full map.

Tkinter tab integration:
    panel = restaurant_map.build_panel(tab_frame, inspection_df)
    panel.pack(fill="both", expand=True)
The optional DataFrame must include CAMIS, BORO, DBA, CUISINE DESCRIPTION,
INSPECTION DATE, Latitude, Longitude, and SCORE. Omit it to load data here.
"""

import io
from math import ceil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

try:
    from visualizations import shared_filters
except ImportError:  # running this file directly from the visualizations folder
    import shared_filters


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "all_inspections.csv"
BOUNDARY_PATH = DATA_DIR / "Borough_Boundaries_20261116.geojson"
DETAIL_SPAN = 35000  # Projected metres, approximately the previous 0.24-degree view.
MAP_ASPECT = 1  # EPSG:3857, matching the street heatmap.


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
    return prepare_data(data)


def prepare_data(data):
    """Derive one mapped restaurant per ID from shared inspection history."""
    data = data.copy()
    required = {
        "CAMIS", "BORO", "DBA", "CUISINE DESCRIPTION",
        "INSPECTION DATE", "Latitude", "Longitude", "SCORE",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    data["CAMIS"] = data["CAMIS"].astype("string").str.strip()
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
    ax.set_aspect(MAP_ASPECT, adjustable="box")
    ax.margins(0)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_axis_off()
    if visible.empty:
        ax.text(
            0.5, 0.5, "No restaurants match the selected filters",
            transform=ax.transAxes, ha="center", va="center", zorder=5,
        )
    scored = visible.loc[visible["score"].notna()]
    unscored = visible.loc[visible["score"].isna()]
    missing_color = "#666666"
    scored_plot = ax.scatter(
        scored["longitude"], scored["latitude"],
        s=scored["score"].map(score_to_area), color="#236a9c",
        alpha=0.45, linewidths=0, zorder=3,
    )
    unscored_plot = ax.scatter(
        unscored["longitude"], unscored["latitude"],
        s=4, color=missing_color, alpha=0.55, linewidths=0, zorder=4,
    )

    handles = [
        ax.scatter([], [], s=score_to_area(score), color="#236a9c",
                   linewidths=0, label=label)
        for score, label in [(0, "0"), (25, "25"), (50, "50+")]
    ]
    if not unscored.empty:
        handles.append(ax.scatter(
            [], [], s=4, color=missing_color, linewidths=0, label="Score unavailable"
        ))
    ax.legend(handles=handles, title="Inspection penalty points", loc="upper left")


    return RegionMap(ax, visible, [scored_plot, unscored_plot])


class MapNavigation:
    """Pointer-centred wheel zoom and left-drag panning, matching the heatmap."""

    def __init__(self, ax, canvas):
        self.ax = ax
        self.canvas = canvas
        self.home_limits = None
        self.drag_start = None
        self.connections = [
            canvas.mpl_connect("scroll_event", self.on_scroll),
            canvas.mpl_connect("button_press_event", self.on_press),
            canvas.mpl_connect("motion_notify_event", self.on_drag),
            canvas.mpl_connect("button_release_event", self.on_release),
            canvas.mpl_connect("figure_leave_event", self.on_release),
        ]

    def set_view(self, xlim, ylim):
        # Match heatmap bounds: cap the viewport at NYC and clamp panning.
        if self.home_limits is not None:
            (west, east), (south, north) = self.home_limits
            width = min(xlim[1] - xlim[0], east - west)
            height = min(ylim[1] - ylim[0], north - south)
            left = min(max(sum(xlim) / 2 - width / 2, west), east - width)
            bottom = min(max(sum(ylim) / 2 - height / 2, south), north - height)
            xlim, ylim = (left, left + width), (bottom, bottom + height)
        # Apply both limits before notifying the aggregation/hover controller.
        self.ax.set_xlim(xlim, emit=False)
        self.ax.set_ylim(ylim, emit=False)
        self.ax.callbacks.process("ylim_changed", self.ax)
        self.canvas.draw_idle()

    def on_scroll(self, event):
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        left, right = self.ax.get_xlim()
        bottom, top = self.ax.get_ylim()
        factor = np.exp(-0.18 * np.clip(event.step, -10, 10))
        width = (right - left) * factor
        height = (top - bottom) * factor
        if min(width, height) < 20:
            return
        x, y = event.xdata, event.ydata
        self.set_view(
            (x + (left - x) * factor, x + (right - x) * factor),
            (y + (bottom - y) * factor, y + (top - y) * factor),
        )

    def on_press(self, event):
        if event.inaxes is self.ax and event.button == 1:
            self.drag_start = (
                event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim(),
                self.ax.bbox.width, self.ax.bbox.height,
            )

    def on_drag(self, event):
        if self.drag_start is None:
            return
        x, y, xlim, ylim, width, height = self.drag_start
        if (event.x - x) ** 2 + (event.y - y) ** 2 < 9:
            return
        dx = (event.x - x) * (xlim[1] - xlim[0]) / width
        dy = (event.y - y) * (ylim[1] - ylim[0]) / height
        self.set_view((xlim[0] - dx, xlim[1] - dx),
                      (ylim[0] - dy, ylim[1] - dy))

    def on_release(self, event):
        self.drag_start = None

    def reset(self):
        self.drag_start = None
        if self.home_limits is not None:
            self.set_view(*self.home_limits)

    def remove(self):
        for connection in self.connections:
            self.canvas.mpl_disconnect(connection)


class RegionMap:
    """Switch between borough summaries and restaurant details as limits change."""

    def __init__(self, ax, rows, detail_plots):
        self.ax = ax
        self.rows = rows
        self.detail_plots = detail_plots
        self.base_sizes = [plot.get_sizes().copy() for plot in detail_plots]
        legend = ax.get_legend()
        self.legend_handles = legend.legend_handles if legend is not None else []
        self.legend_sizes = [handle.get_sizes().copy() for handle in self.legend_handles]
        self.summary_plot = ax.scatter([], [], color="#236a9c", alpha=0.65, zorder=5)
        self.labels = []
        self.hover = None
        self.callbacks = [
            ax.callbacks.connect("xlim_changed", self.update),
            ax.callbacks.connect("ylim_changed", self.update),
        ]
        self.update()

    def update(self, ax=None):
        west, east = sorted(self.ax.get_xlim())
        south, north = sorted(self.ax.get_ylim())
        span = max(east - west, north - south)
        detailed = span <= DETAIL_SPAN
        # Grow diameter gently with zoom, capped at twice its original size.
        diameter_scale = np.clip((DETAIL_SPAN / span) ** 0.25, 1, 2)
        area_scale = diameter_scale ** 2
        for plot, sizes in zip(self.detail_plots, self.base_sizes):
            plot.set_visible(detailed)
            plot.set_sizes(sizes * area_scale)
        for handle, sizes in zip(self.legend_handles, self.legend_sizes):
            handle.set_sizes(sizes * area_scale)
        self.summary_plot.set_visible(not detailed)
        for label in self.labels:
            label.remove()
        self.labels.clear()
        visible = self.rows.loc[
            self.rows["longitude"].between(west, east)
            & self.rows["latitude"].between(south, north)
        ]
        hover_rows = visible
        if not detailed:
            # Aggregate after all filters and viewport bounds have been applied.
            hover_rows = visible.groupby("BORO", dropna=False).agg(
                longitude=("longitude", "mean"), latitude=("latitude", "mean"),
                count=("CAMIS", "nunique"),
            ).reset_index()
            self.summary_plot.set_offsets(hover_rows[["longitude", "latitude"]].to_numpy())
            self.summary_plot.set_sizes(80 + 0.25 * hover_rows["count"].to_numpy())
            for row in hover_rows.itertuples():
                borough = row.BORO if pd.notna(row.BORO) else "Unknown borough"
                self.labels.append(self.ax.text(
                    row.longitude, row.latitude, f"{borough}\n{row.count:,}",
                    ha="center", va="center", fontsize=9, zorder=6,
                ))
            hover_rows["tooltip"] = [
                f"{row.BORO if pd.notna(row.BORO) else 'Unknown borough'}\n"
                f"Restaurants: {row.count:,}\n"
                "Current filters and visible map area"
                for row in hover_rows.itertuples()
            ]
        legend = self.ax.get_legend()
        if legend is not None:
            legend.set_visible(detailed)
        if self.hover is not None:
            self.hover.remove()
        self.hover = RestaurantHover(self.ax, hover_rows)
        if not detailed:
            self.hover.hit_areas = self.summary_plot.get_sizes()
        else:
            self.hover.hit_areas = (
                hover_rows["score"].map(
                    lambda score: score_to_area(score) if pd.notna(score) else 4
                ).to_numpy() * area_scale
            )
        self.ax.figure.canvas.draw_idle()

    def remove(self):
        for callback in self.callbacks:
            self.ax.callbacks.disconnect(callback)
        if self.hover is not None:
            self.hover.remove()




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
        self.hit_areas = None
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
        if self.ax.get_navigate_mode() is not None:
            self.hide()
            return
        if event.inaxes is not self.ax or event.button is not None or not len(self.pixels):
            self.hide()
            return
        # Vectorized screen-distance lookup avoids testing thousands of marker paths.
        delta = self.pixels - (event.x, event.y)
        distances = np.einsum("ij,ij->i", delta, delta)
        index = int(distances.argmin())
        radius = 6
        if self.hit_areas is not None:
            radius = max(radius, np.sqrt(self.hit_areas[index]) / 2)
        if distances[index] > (radius * self.ax.figure.dpi / 72) ** 2:
            self.hide()
            return
        if index == self.selected:
            return
        self.selected = index
        restaurant = self.rows.iloc[index]
        self.annotation.xy = self.coordinates[index]
        # Place the tooltip towards the centre to keep it inside the canvas.
        right = event.x > self.ax.bbox.x0 + self.ax.bbox.width / 2
        upper = event.y > self.ax.bbox.y0 + self.ax.bbox.height / 2
        self.annotation.set_position((-12 if right else 12, -12 if upper else 12))
        self.annotation.set_ha("right" if right else "left")
        self.annotation.set_va("top" if upper else "bottom")
        if "tooltip" in restaurant:
            text = restaurant["tooltip"]
        else:
            name = restaurant.get("DBA")
            cuisine = restaurant.get("CUISINE DESCRIPTION")
            name = str(name).strip() if pd.notna(name) else "Restaurant name unavailable"
            cuisine = str(cuisine).strip() if pd.notna(cuisine) else "Unavailable"
            score = restaurant["score"]
            score_text = f"Inspection score: {score:g}" if pd.notna(score) else "Score unavailable"
            date = restaurant["inspection_date"].strftime("%Y-%m-%d")
            text = f"{name}\nCuisine: {cuisine}\nInspection date: {date}\n{score_text}"
        self.annotation.set_text(text)
        self.annotation.set_visible(True)
        self.repaint()

    def remove(self):
        for connection in self.connections:
            self.canvas.mpl_disconnect(connection)
        self.annotation.remove()
        self.background = None


def build_panel(parent, df=None):
    """One restaurant-map entry with persistent bubble and heatmap views."""
    import tkinter as tk
    from tkinter import ttk

    frame = ttk.Frame(parent)
    switches = ttk.Frame(frame, padding=(12, 8))
    switches.pack(fill="x")
    selected = tk.StringVar(value="Bubbles")
    body = ttk.Frame(frame)
    body.pack(fill="both", expand=True)
    panels = {}
    active = None

    def switch_view():
        nonlocal active
        view = None
        if active is not None and hasattr(panels[active], "ax"):
            previous = panels[active]
            view = (previous.ax.get_xlim(), previous.ax.get_ylim())
            if active == "Heatmap":
                previous._on_release(None)
            else:
                previous.navigation.on_release(None)
        name = selected.get()
        if name not in panels:
            if name == "Bubbles":
                panels[name] = _build_bubble_panel(body, df)
            else:
                if __package__:
                    from . import heatmap
                else:
                    import heatmap
                panels[name] = heatmap.build_panel(body, df)
        for panel in panels.values():
            panel.pack_forget()
        target = panels[name]
        target.pack(fill="both", expand=True)
        if view is not None and hasattr(target, "ax"):
            if name == "Bubbles":
                target.navigation.set_view(*view)
            else:
                xlim, ylim = target._constrain_view(*view)
                target.ax.set_xlim(xlim, emit=False)
                target.ax.set_ylim(ylim, emit=False)
                target.ax.callbacks.process("ylim_changed", target.ax)
                target.canvas.draw_idle()
        active = name

    for name in ("Bubbles", "Heatmap"):
        ttk.Radiobutton(
            switches, text=name, value=name, variable=selected,
            command=switch_view,
        ).pack(side="left", padx=(0, 12))
    switch_view()
    return frame


def _build_bubble_panel(parent, df=None):
    """Return a Tkinter panel using shared raw history or locally loaded data."""
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    map_data = load_map_data() if df is None else prepare_data(df)
    boroughs = gpd.read_file(BOUNDARY_PATH)
    if boroughs.empty or boroughs.crs is None:
        raise ValueError("The borough boundary file must contain geometry and a CRS.")
    boroughs = boroughs.to_crs("EPSG:3857")
    # Keep prepare_data() geographic for other callers, and project only the display copy.
    points = gpd.GeoSeries(
        gpd.points_from_xy(map_data["longitude"], map_data["latitude"]),
        index=map_data.index, crs="EPSG:4326",
    ).to_crs("EPSG:3857")
    map_data = map_data.assign(longitude=points.x, latitude=points.y)

    frame = ttk.Frame(parent, padding=(12, 10))
    controls = ttk.Frame(frame)
    controls.pack(fill="x", pady=(0, 8))
    ttk.Label(controls, text="Borough").pack(side="left", padx=(0, 6))
    borough_var = tk.StringVar(value="All boroughs")
    borough_dropdown = ttk.Combobox(
        controls, textvariable=borough_var, state="readonly", width=16,
        values=["All boroughs", "Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"],
    )
    borough_dropdown.pack(side="left", padx=(0, 18))

    cuisine_names = map_data["CUISINE DESCRIPTION"].astype("string").str.strip()
    cuisines = sorted((name for name in cuisine_names.dropna().unique() if name),
                      key=str.casefold)
    ttk.Label(controls, text="Cuisine").pack(side="left", padx=(0, 6))
    cuisine_var = tk.StringVar(value="All cuisines")
    cuisine_dropdown = ttk.Combobox(
        controls, textvariable=cuisine_var, values=["All cuisines"] + cuisines,
        state="readonly", width=28,
    )
    cuisine_dropdown.pack(side="left")

    scores = map_data["score"].dropna()
    max_score = ceil(scores.max()) if not scores.empty else 0

    def score_limit(position):
        # Half the track covers 0-20; the rest covers higher scores.
        # Reserve the final position for all scores, including missing scores.
        position = float(position)
        if position >= 1000:
            return None
        return round(float(np.interp(
            position, [0, 500, 999], [0, min(20, max_score), max_score]
        )))
    score_row = ttk.Frame(frame)
    score_row.pack(fill="x", pady=(0, 8))
    ttk.Label(score_row, text="Maximum inspection score").pack(side="left", padx=(0, 8))
    score_var = tk.DoubleVar(value=1000)
    score_text = tk.StringVar(value="All scores")
    score_slider = ttk.Scale(
        score_row, from_=0, to=1000, variable=score_var,
        orient="horizontal", length=360,
    )
    score_slider.pack(side="left", padx=(0, 8))
    ttk.Label(score_row, textvariable=score_text, width=12).pack(side="left")
    if scores.empty:
        score_slider.state(["disabled"])

    figure = Figure(figsize=(9, 6), dpi=72)
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    canvas = FigureCanvasTkAgg(figure, master=frame)
    navigation_row = ttk.Frame(frame)
    navigation_row.pack(fill="x", pady=(0, 5))
    ttk.Label(navigation_row, text="Scroll to zoom | Left-drag to pan").pack(side="left")
    reset_button = ttk.Button(navigation_row, text="Reset view")
    reset_button.pack(side="right")
    canvas.get_tk_widget().pack(fill="both", expand=True)
    ax = figure.subplots()
    borough_names = map_data["BORO"].str.casefold()
    hover = None
    navigation = MapNavigation(ax, canvas)
    reset_button.configure(command=navigation.reset)

    def show_score_limit(value):
        limit = score_limit(value)
        score_text.set("All scores" if limit is None else f"<= {limit}")

    def update_map(event=None):
        nonlocal hover
        view = (ax.get_xlim(), ax.get_ylim()) if hover is not None else None
        limit = score_limit(score_var.get())
        show_score_limit(score_var.get())
        matches = pd.Series(True, index=map_data.index)
        if borough_var.get() != "All boroughs":
            matches &= borough_names.eq(borough_var.get().casefold()).fillna(False)
        if cuisine_var.get() != "All cuisines":
            matches &= cuisine_names.eq(cuisine_var.get()).fillna(False)
        if limit is not None:
            matches &= map_data["score"].le(limit).fillna(False)
        # Remove old event handlers before replacing points and the cached background.
        if hover is not None:
            hover.remove()
        ax.clear()
        hover = draw_restaurant_map(ax, map_data.loc[matches], boroughs)
        navigation.home_limits = (ax.get_xlim(), ax.get_ylim())
        if view is not None:
            navigation.set_view(*view)
        canvas.draw_idle()

    def apply_score(event=None):
        update_map()

    def cleanup(event):
        if event.widget is frame:
            navigation.remove()
            if hover is not None:
                hover.remove()

    token = object()  # marks changes made by this tab

    def publish_filters(event=None):
        """Borough and cuisine are shared with the other tabs."""
        shared_filters.filters.set(
            borough=None if borough_var.get() == "All boroughs" else borough_var.get(),
            cuisine=None if cuisine_var.get() == "All cuisines" else cuisine_var.get(),
            source=token,
        )
        update_map()

    def apply_shared_filters():
        """Another tab changed the borough or cuisine: follow it."""
        borough_var.set(shared_filters.filters.borough or "All boroughs")
        cuisine_var.set(shared_filters.filters.cuisine or "All cuisines")
        update_map()

    borough_dropdown.bind("<<ComboboxSelected>>", publish_filters)
    cuisine_dropdown.bind("<<ComboboxSelected>>", publish_filters)
    shared_filters.link(frame, apply_shared_filters, token)
    # Start from whatever the other tabs have selected
    borough_var.set(shared_filters.filters.borough or "All boroughs")
    cuisine_var.set(shared_filters.filters.cuisine or "All cuisines")
    score_slider.configure(command=show_score_limit)
    score_slider.bind("<ButtonRelease-1>", apply_score)
    score_slider.bind("<KeyRelease>", apply_score)
    frame.bind("<Destroy>", cleanup, add="+")
    frame.ax = ax
    frame.canvas = canvas
    frame.navigation = navigation
    update_map()
    return frame


def main():
    import tkinter as tk

    root = tk.Tk()
    root.title("NYC Restaurant Inspection Scores")
    root.geometry("1100x780")
    build_panel(root).pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()