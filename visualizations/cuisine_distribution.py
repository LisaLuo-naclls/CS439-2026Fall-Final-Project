"""
Distribution of cuisine types per borough (Nathan).

Place this file in the visualizations/ folder of the repo.

Run on its own:   python cuisine_distribution.py
Use in main app:  from visualizations import cuisine_distribution
                  panel = cuisine_distribution.build_panel(tab_frame, df)
                  panel.pack(fill="both", expand=True)

Expects the inspection history in data/all_inspections.csv (or the
all_inspections.csv.part1 / .part2 files). Load it ONCE with load_data().

How the year works: picking year Y shows every restaurant using its most
recent inspection in year Y or earlier. A restaurant whose latest inspection
was in 2026 therefore still appears under 2015 if it was inspected in 2015.
"All years" uses each restaurant's most recent inspection overall.

Borough is chosen by clicking a small map (data/Borough_Boundaries_*.geojson).
Click a borough to select it; click it again, or click the water, for all.
NOTE: the dataset only contains restaurants that are active today, so older
years only show restaurants that survived to today.
"""

import glob
import io
import json
import math
import os
import tkinter as tk
from tkinter import ttk

import numpy as np
import pandas as pd
import matplotlib.patheffects as path_effects
from matplotlib.patches import Polygon
from matplotlib.path import Path
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

BOROUGHS = ["All", "Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]

TOP_N = 10          # always show exactly this many bar slots
MAX_LABEL_LEN = 24  # cuisine names longer than this get cut off with "..."

# Paths to the data, built from this file's location so it works from any folder
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
ALL_CSV = os.path.join(DATA_DIR, "all_inspections.csv")
PART1 = ALL_CSV + ".part1"
PART2 = ALL_CSV + ".part2"

COLUMNS = ["CAMIS", "BORO", "CUISINE DESCRIPTION", "INSPECTION DATE"]


def load_data():
    """
    Load the inspection history ONCE and return a slim DataFrame with one row
    per restaurant per inspection date, sorted oldest to newest.
    """
    if os.path.exists(ALL_CSV):
        df = pd.read_csv(ALL_CSV, usecols=COLUMNS, dtype={"BORO": str})
    else:  # the repo stores the file as two halves; glue the bytes back together
        with open(PART1, "rb") as f1, open(PART2, "rb") as f2:
            raw = f1.read() + f2.read()
        df = pd.read_csv(io.BytesIO(raw), usecols=COLUMNS, dtype={"BORO": str})

    # >>> BORO == 0 FILTER #1 of 2 (comment out the next line to keep them) <<<
    df = df[df["BORO"].isin(BOROUGHS[1:])]  # removes the BORO == 0 rows
    df = df.dropna(subset=["CUISINE DESCRIPTION"])

    df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
    df = df.dropna(subset=["INSPECTION DATE"])
    df["YEAR"] = df["INSPECTION DATE"].dt.year

    # The file has one row per violation; keep one row per inspection, and
    # sort by date so "keep='last'" later means "most recent inspection".
    df = df.drop_duplicates(subset=["CAMIS", "INSPECTION DATE"], keep="last")
    df = df.sort_values("INSPECTION DATE")
    return df


# ----------------------------------------------------------------------
# Clickable borough map
# ----------------------------------------------------------------------
BAR_COLOR = "#4C78A8"
MAP_BASE = "#DDE4EC"       # normal borough
MAP_HOVER = "#A9C4DF"      # mouse is over it
MAP_SELECTED = BAR_COLOR   # chosen borough
MAX_POINTS_PER_SHAPE = 250  # simplify outlines so hovering stays smooth
MIN_SHAPE_AREA = 2e-6       # drop tiny islands (square degrees)

# Nudge a few labels (in degrees lon, lat) so they sit nicely on the map
LABEL_OFFSETS = {
    "Manhattan": (-0.025, 0.02),
}
# Labels placed beside the borough (not on it): right-aligned, always dark text
OUTSIDE_LABELS = {"Manhattan"}


def _ring_area_centroid(ring):
    """Area and centroid of a polygon ring (shoelace formula)."""
    x, y = ring[:, 0], ring[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = cross.sum() / 2
    if area == 0:
        return 0.0, (x.mean(), y.mean())
    cx = ((x + x2) * cross).sum() / (6 * area)
    cy = ((y + y2) * cross).sum() / (6 * area)
    return abs(area), (cx, cy)


def load_borough_shapes():
    """
    Read the borough GeoJSON and return {borough name: [rings]}, where each
    ring is an (N, 2) array of (lon, lat). Outlines are simplified a bit.
    """
    matches = glob.glob(os.path.join(DATA_DIR, "Borough_Boundaries*.geojson"))
    if not matches:
        raise FileNotFoundError("Borough_Boundaries*.geojson not found in data/")
    with open(matches[0], encoding="utf-8") as f:
        geo = json.load(f)

    shapes = {}
    for feature in geo["features"]:
        name = feature["properties"]["boroname"]
        geom = feature["geometry"]
        polygons = (geom["coordinates"] if geom["type"] == "MultiPolygon"
                    else [geom["coordinates"]])
        rings = []
        for polygon in polygons:
            ring = np.array(polygon[0])[:, :2]  # outer ring only
            area, _ = _ring_area_centroid(ring)
            if area < MIN_SHAPE_AREA:
                continue
            step = max(1, len(ring) // MAX_POINTS_PER_SHAPE)
            ring = ring[::step]
            rings.append(ring)
        shapes[name] = rings
    return shapes


class BoroughMap:
    """
    A small matplotlib map of the five boroughs.
    Hover highlights a borough, click selects it. Clicking the selected
    borough again, or clicking the water, goes back to "All".
    Calls on_select(name) whenever the selection changes ("All" or a borough).
    """

    def __init__(self, on_select, selected="All"):
        self.on_select = on_select
        self.selected = selected
        self.hovered = None
        self.canvas = None
        self.tk_widget = None

        self.shapes = load_borough_shapes()
        self.paths = {n: [Path(r) for r in rings]
                      for n, rings in self.shapes.items()}

        self.fig = Figure(figsize=(3.4, 3.9))
        self.ax = self.fig.add_axes([0.02, 0.08, 0.96, 0.78])
        self.ax.set_axis_off()

        all_pts = np.vstack([r for rings in self.shapes.values() for r in rings])
        self.ax.set_xlim(all_pts[:, 0].min() - 0.01, all_pts[:, 0].max() + 0.01)
        self.ax.set_ylim(all_pts[:, 1].min() - 0.01, all_pts[:, 1].max() + 0.01)
        # Keep the map from looking stretched (1 degree lon < 1 degree lat)
        self.ax.set_aspect(1 / math.cos(math.radians(40.7)))

        self.patches = {}
        self.labels = {}
        for name, rings in self.shapes.items():
            self.patches[name] = []
            for ring in rings:
                patch = Polygon(ring, closed=True, facecolor=MAP_BASE,
                                edgecolor="white", linewidth=0.8)
                self.ax.add_patch(patch)
                self.patches[name].append(patch)

            biggest = max(rings, key=lambda r: _ring_area_centroid(r)[0])
            _, (cx, cy) = _ring_area_centroid(biggest)
            dx, dy = LABEL_OFFSETS.get(name, (0.0, 0.0))
            self.labels[name] = self.ax.text(
                cx + dx, cy + dy, name.replace(" ", "\n"),
                ha="right" if name in OUTSIDE_LABELS else "center",
                va="center", fontsize=8.5, fontweight="bold", color="#2B3A4A",
                zorder=5,
            )

        self.title = self.fig.text(0.5, 0.93, "", ha="center", va="center",
                                   fontsize=12, fontweight="bold")
        self.hint = self.fig.text(0.5, 0.025,
                                  "Click a borough  |  click again for all",
                                  ha="center", va="center", fontsize=8,
                                  color="#7A8794")
        self._restyle()

    # --- connecting to a canvas (Tk or any matplotlib canvas) ---
    def attach(self, canvas, tk_widget=None):
        self.canvas = canvas
        self.tk_widget = tk_widget
        canvas.mpl_connect("motion_notify_event", self.on_motion)
        canvas.mpl_connect("button_press_event", self.on_click)
        canvas.mpl_connect("figure_leave_event", self.on_leave)

    # --- logic ---
    def borough_at(self, lon, lat):
        """Name of the borough containing this point, or None (water)."""
        for name, paths in self.paths.items():
            if any(p.contains_point((lon, lat)) for p in paths):
                return name
        return None

    def _event_borough(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return None
        return self.borough_at(event.xdata, event.ydata)

    def on_motion(self, event):
        name = self._event_borough(event)
        if name != self.hovered:
            self.hovered = name
            if self.tk_widget is not None:
                self.tk_widget.config(cursor="hand2" if name else "")
            self._restyle()

    def on_leave(self, _event):
        if self.hovered is not None:
            self.hovered = None
            if self.tk_widget is not None:
                self.tk_widget.config(cursor="")
            self._restyle()

    def on_click(self, event):
        if event.inaxes is not self.ax:
            return
        name = self._event_borough(event)
        self.set_selected("All" if name in (None, self.selected) else name)

    def set_selected(self, name):
        if name != self.selected:
            self.selected = name
            self._restyle()
            self.on_select(name)

    def _restyle(self):
        for name, patches in self.patches.items():
            if name == self.selected:
                color = MAP_SELECTED
            elif name == self.hovered:
                color = MAP_HOVER
            else:
                color = MAP_BASE
            for patch in patches:
                patch.set_facecolor(color)

            label = self.labels[name]
            if name == self.selected and name not in OUTSIDE_LABELS:
                label.set_color("white")
                label.set_path_effects([])
            else:
                label.set_color("#2B3A4A")
                label.set_path_effects(
                    [path_effects.withStroke(linewidth=2.5, foreground="white")])

        shown = "All boroughs" if self.selected == "All" else self.selected
        self.title.set_text(shown)
        if self.canvas is not None:
            self.canvas.draw_idle()


def shorten(name, max_len=MAX_LABEL_LEN):
    """Cut long cuisine names so every label has a similar width."""
    return name if len(name) <= max_len else name[: max_len - 3] + "..."


def make_figure(df, borough="All", year=None, top_n=TOP_N):
    """
    Build a horizontal bar chart of the most common cuisines.

    The layout is fixed (same figure size, same left margin, same number of
    bar slots, same bar thickness) so the chart doesn't jump around when the
    filters change. If fewer than top_n cuisines exist, the extra slots are
    simply left empty.

    df      : the DataFrame from load_data() (one row per inspection)
    borough : "All" or one of the five borough names
    year    : an int year, or None for all years
    top_n   : number of bar slots

    Returns a matplotlib Figure (does not call plt.show()).
    """
    # Each restaurant's most recent inspection in `year` or earlier
    # (df is sorted oldest to newest, so keep="last" is the latest one)
    data = df if year is None else df[df["YEAR"] <= year]
    data = data.drop_duplicates(subset="CAMIS", keep="last")

    # >>> BORO == 0 FILTER #2 of 2 (comment out the next line to keep them) <<<
    data = data[data["BORO"].isin(BOROUGHS[1:])]  # removes the BORO == 0 rows
    if borough != "All":
        data = data[data["BORO"] == borough]

    total = len(data)
    counts = data["CUISINE DESCRIPTION"].value_counts().head(top_n)  # largest first

    year_text = "All years" if year is None else f"as of {year}"

    fig = Figure(figsize=(9, 5.5))
    # Fixed margins instead of tight_layout, so the axes never move
    fig.subplots_adjust(left=0.27, right=0.95, top=0.88, bottom=0.12)
    ax = fig.subplots()
    ax.set_title(f"Top {top_n} cuisine types: {borough}, {year_text}", fontsize=13)
    ax.set_xlabel(f"Number of restaurants (total in selection: {total:,})")
    ax.spines[["top", "right"]].set_visible(False)

    # Always the same y-range: top_n slots, slot 0 at the top
    ax.set_ylim(-0.6, top_n - 0.4)
    ax.invert_yaxis()

    if total == 0:
        ax.set_yticks([])
        ax.set_xticks([])
        ax.text(0.5, 0.5, "No restaurants for this selection",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        return fig

    positions = list(range(len(counts)))
    ax.barh(positions, counts.values, height=0.7, color=BAR_COLOR)

    ax.set_yticks(positions)
    ax.set_yticklabels([shorten(name) for name in counts.index])

    # Label each bar with its count and share of the selection
    top_value = counts.max()
    for pos, value in zip(positions, counts.values):
        ax.text(
            value + top_value * 0.01,
            pos,
            f"{value:,} ({value / total:.1%})",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, top_value * 1.3)  # room for the labels
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # no 0.5 restaurants
    return fig


def build_panel(parent, df):
    """
    Build the interactive panel: a clickable borough map on the left, the
    chart on the right, and above them a year slider with an "All years"
    checkbox (which greys out the slider while checked).
    df is only filtered here, never reloaded.
    Returns a ttk.Frame; the caller is responsible for packing it.
    """
    frame = ttk.Frame(parent)

    # ---------- top row: year slider + "All years" ----------
    controls = ttk.Frame(frame)
    controls.pack(side="top", fill="x", padx=10, pady=(8, 0))

    min_year = int(df["YEAR"].min())
    max_year = int(df["YEAR"].max())

    ttk.Label(controls, text="Year:").pack(side="left")
    slider = ttk.Scale(controls, from_=min_year, to=max_year,
                       orient="horizontal", length=250)
    slider.set(max_year)
    slider.pack(side="left", padx=(5, 5))

    year_label = ttk.Label(controls, text=str(max_year), width=5)
    year_label.pack(side="left", padx=(0, 10))

    all_years_var = tk.BooleanVar(value=True)  # checked by default
    ttk.Checkbutton(
        controls, text="All years", variable=all_years_var,
        command=lambda: on_all_years_toggle(),
    ).pack(side="left")

    # ---------- body: map on the left, chart on the right ----------
    body = ttk.Frame(frame)
    body.pack(side="top", fill="both", expand=True)

    state = {"canvas": None, "last_key": None}

    borough_map = BoroughMap(on_select=lambda _name: refresh())
    map_canvas = FigureCanvasTkAgg(borough_map.fig, master=body)
    map_widget = map_canvas.get_tk_widget()
    map_widget.pack(side="left", fill="y", padx=(10, 0), pady=8)
    borough_map.attach(map_canvas, map_widget)
    map_canvas.draw()

    chart_frame = ttk.Frame(body)
    chart_frame.pack(side="left", fill="both", expand=True)

    def current_year():
        return round(float(slider.get()))

    def refresh():
        year = None if all_years_var.get() else current_year()
        key = (borough_map.selected, year)
        if key == state["last_key"]:  # nothing changed, skip redraw
            return
        state["last_key"] = key

        fig = make_figure(df, borough_map.selected, year)
        new_canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        new_canvas.draw()
        new_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        if state["canvas"] is not None:
            state["canvas"].get_tk_widget().destroy()
        state["canvas"] = new_canvas

    def update_slider_look():
        # ttk.Scale visibly greys out when disabled
        if all_years_var.get():
            slider.state(["disabled"])
            year_label.config(foreground="gray")
        else:
            slider.state(["!disabled"])
            year_label.config(foreground="black")

    def on_all_years_toggle():
        update_slider_look()
        refresh()

    def on_slider_move(_value):
        year_label.config(text=str(current_year()))
        refresh()

    def on_slider_release(_event):
        slider.set(current_year())  # snap handle to a whole year

    slider.config(command=on_slider_move)
    slider.bind("<ButtonRelease-1>", on_slider_release)

    update_slider_look()  # starts greyed out because "All years" is checked
    refresh()
    return frame


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Cuisine Distribution")
    data = load_data()
    build_panel(root, data).pack(fill="both", expand=True)
    root.mainloop()