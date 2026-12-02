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
The chart starts on the top 10 cuisines; scroll (wheel or scrollbar) for more.

CUISINE FOCUS MODE: click a bar (or type in the search box) to pick one cuisine.
The map then shades each borough by that cuisine's share of its restaurants
(or count), and the chart ranks the five boroughs. Press Esc or "Clear" to leave.
main.py calls prepare_data(raw_df) once, then build_panel(parent, prepared_df).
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

import matplotlib
import numpy as np
import pandas as pd
import matplotlib.patheffects as path_effects
from matplotlib.patches import Polygon
from matplotlib.path import Path
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

BOROUGHS = ["All", "Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]

TOP_N = 10          # always show exactly this many bar slots
MAX_LABEL_LEN = 24  # cuisine names longer than this get cut off with "..."

# Paths to the data, built from this file's location so it works from any folder
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
ALL_CSV = os.path.join(DATA_DIR, "all_inspections.csv")
PART1 = ALL_CSV + ".part1"
PART2 = ALL_CSV + ".part2"

COLUMNS = ["CAMIS", "BORO", "CUISINE DESCRIPTION", "INSPECTION DATE"]


def prepare_data(raw):
    """
    Turn the shared raw inspection DataFrame (as loaded by the main app) into
    a slim frame with one row per restaurant per inspection date, sorted
    oldest to newest. The input frame is not modified.
    """
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(
            f"cuisine_distribution needs columns {missing}, which are not in "
            f"the inspection data (found: {list(raw.columns)})"
        )

    df = raw[COLUMNS].copy()
    df["BORO"] = df["BORO"].astype(str)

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


def load_data():
    """Standalone use only: read the CSV(s) yourself, then prepare_data()."""
    if os.path.exists(ALL_CSV):
        raw = pd.read_csv(ALL_CSV, usecols=COLUMNS, dtype={"BORO": str})
    else:  # the repo stores the file as two halves; glue the bytes back together
        with open(PART1, "rb") as f1, open(PART2, "rb") as f2:
            data = f1.read() + f2.read()
        raw = pd.read_csv(io.BytesIO(data), usecols=COLUMNS, dtype={"BORO": str})
    return prepare_data(raw)


# ----------------------------------------------------------------------
# Clickable borough map
# ----------------------------------------------------------------------
BAR_COLOR = "#4C78A8"
MAP_BASE = "#DDE4EC"       # normal borough
MAP_HOVER = "#A9C4DF"      # mouse is over it
MAP_SELECTED = BAR_COLOR   # chosen borough
FOCUS_CMAP = matplotlib.colormaps["YlOrRd"]  # warm scale, so it never looks like
                                              # the blue "selected" color
FOCUS_ZERO = "#E9E9E9"                        # boroughs with none of the cuisine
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


# Fixed color scales for cuisine focus mode. They do NOT depend on the chosen
# cuisine, so the same color always means the same value (1.6% looks different
# from 25% for every cuisine). The caps come from the real data: the highest
# borough share of any cuisine is about 24% and the highest count about 2,400.
FOCUS_SCALES = {
    "share": {
        "norm": lambda v: math.sqrt(v / 0.25),  # square root: keeps small shares apart
        "ticks": [(0, "0"), (0.01, "1%"), (0.05, "5%"), (0.10, "10%"),
                  (0.15, "15%"), (0.25, "25%+")],
        "caption": "Same scale for all cuisines (square root)  |  gray = none",
    },
    "count": {
        "norm": lambda v: math.log1p(v) / math.log1p(2500),  # log: counts span 1 to 2,400
        "ticks": [(1, "1"), (10, "10"), (100, "100"),
                  (1000, "1k"), (2500, "2.5k+")],
        "caption": "Same scale for all cuisines (log)  |  gray = none",
    },
}
FOCUS_T_MIN = 0.12  # use the colormap from 0.12 to 1.0 (skip the near-white end)


def focus_color(value, metric):
    """
    Color for a value on the fixed focus scale.
    Returns (rgba color, is_dark) where is_dark says to use white text on it.
    """
    if value <= 0:
        return FOCUS_ZERO, False
    t = min(max(FOCUS_SCALES[metric]["norm"](value), 0.0), 1.0)
    rgba = FOCUS_CMAP(FOCUS_T_MIN + (1 - FOCUS_T_MIN) * t)
    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    return rgba, luminance < 0.5


class BoroughMap:
    """
    A small matplotlib map of the five boroughs.
    Hover highlights a borough, click selects it. Clicking the selected
    borough again, or clicking the water, goes back to "All".
    Calls on_select(name) whenever the selection changes ("All" or a borough).

    Normal mode: the selected borough is filled dark blue.
    Focus mode (set_focus): boroughs are shaded by a value (e.g. the share of
    one cuisine) and the selected borough gets a thick dark outline instead.
    """

    def __init__(self, on_select, selected="All"):
        self.on_select = on_select
        self.selected = selected
        self.hovered = None
        self.focus = None  # None, or a dict describing the focus shading
        self.canvas = None
        self.tk_widget = None

        self.shapes = load_borough_shapes()
        self.paths = {n: [Path(r) for r in rings]
                      for n, rings in self.shapes.items()}

        self.fig = Figure(figsize=(3.4, 3.9))
        self.ax = self.fig.add_axes([0.02, 0.17, 0.96, 0.69])
        self.ax.set_axis_off()

        all_pts = np.vstack([r for rings in self.shapes.values() for r in rings])
        self.ax.set_xlim(all_pts[:, 0].min() - 0.01, all_pts[:, 0].max() + 0.01)
        self.ax.set_ylim(all_pts[:, 1].min() - 0.01, all_pts[:, 1].max() + 0.01)
        # Keep the map from looking stretched (1 degree lon < 1 degree lat)
        self.ax.set_aspect(1 / math.cos(math.radians(40.7)))

        self.patches = {}
        self.labels = {}
        self.base_text = {}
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
            self.base_text[name] = name.replace(" ", "\n")
            self.labels[name] = self.ax.text(
                cx + dx, cy + dy, self.base_text[name],
                ha="right" if name in OUTSIDE_LABELS else "center",
                va="center", fontsize=8.5, fontweight="bold", color="#2B3A4A",
                zorder=5,
            )

        self.title = self.fig.text(0.5, 0.945, "", ha="center", va="center",
                                   fontsize=12, fontweight="bold")
        self.subtitle = self.fig.text(0.5, 0.895, "", ha="center", va="center",
                                      fontsize=9, color="#4A5866")

        # Color legend (only visible in focus mode)
        self.legend_ax = self.fig.add_axes([0.15, 0.115, 0.7, 0.025])
        t = FOCUS_T_MIN + (1 - FOCUS_T_MIN) * np.linspace(0, 1, 100)
        self.legend_ax.imshow(FOCUS_CMAP(t)[None, :, :], aspect="auto",
                              extent=(0, 1, 0, 1))
        self.legend_ax.set_axis_off()
        self.legend_artists = []  # tick marks + tick labels, rebuilt per metric

        self.hint = self.fig.text(0.5, 0.035, "", ha="center", va="center",
                                  fontsize=8, color="#7A8794")
        self._restyle()

    # --- connecting to a canvas (Tk or any matplotlib canvas) ---
    def attach(self, canvas, tk_widget=None):
        self.canvas = canvas
        self.tk_widget = tk_widget
        canvas.mpl_connect("motion_notify_event", self.on_motion)
        canvas.mpl_connect("button_press_event", self.on_click)
        canvas.mpl_connect("figure_leave_event", self.on_leave)

    # --- focus mode ---
    def set_focus(self, cuisine, metric, values, texts):
        """
        metric: "share" or "count" (picks the fixed color scale)
        values: {borough: number} used for the color
        texts : {borough: string} shown under each borough's name
        """
        self.focus = {"cuisine": cuisine, "metric": metric,
                      "values": values, "texts": texts}
        self._draw_legend_ticks(metric)
        self._restyle()

    def clear_focus(self):
        if self.focus is not None:
            self.focus = None
            self._restyle()

    def _draw_legend_ticks(self, metric):
        for artist in self.legend_artists:
            artist.remove()
        self.legend_artists = []
        scale = FOCUS_SCALES[metric]
        for value, label in scale["ticks"]:
            x = min(max(scale["norm"](value), 0.0), 1.0) if value > 0 else 0.0
            line = self.legend_ax.vlines(x, 0, 0.35, color="white", linewidth=1)
            text = self.legend_ax.text(x, -0.25, label, transform=self.legend_ax.transData,
                                       ha="center", va="top", fontsize=7,
                                       color="#4A5866")
            self.legend_artists += [line, text]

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
        focus = self.focus
        for name, patches in self.patches.items():
            is_selected = name == self.selected
            is_hovered = name == self.hovered

            dark = False
            if focus:
                face, dark = focus_color(focus["values"][name], focus["metric"])
                if is_selected:
                    edge, width, z = "#14202E", 2.0, 3   # thick dark outline
                elif is_hovered:
                    edge, width, z = "#6B7C8F", 1.8, 2
                else:
                    edge, width, z = "white", 0.8, 1
            else:
                face = (MAP_SELECTED if is_selected
                        else MAP_HOVER if is_hovered else MAP_BASE)
                edge, width, z = "white", 0.8, 1

            for patch in patches:
                patch.set_facecolor(face)
                patch.set_edgecolor(edge)
                patch.set_linewidth(width)
                patch.set_zorder(z)

            label = self.labels[name]
            label.set_text(self.base_text[name] + (
                "\n" + focus["texts"][name] if focus else ""))
            dark_fill = dark if focus else is_selected
            if dark_fill and name not in OUTSIDE_LABELS:
                label.set_color("white")
                label.set_path_effects([])
            else:
                label.set_color("#2B3A4A")
                label.set_path_effects(
                    [path_effects.withStroke(linewidth=2.5, foreground="white")])

        shown = "All boroughs" if self.selected == "All" else self.selected
        self.title.set_text(shown)
        if focus:
            self.subtitle.set_text(f"Focus: {focus['cuisine']}")
            self.hint.set_text(FOCUS_SCALES[focus["metric"]]["caption"])
        else:
            self.subtitle.set_text("")
            self.hint.set_text("Click a borough  |  click again for all")
        self.legend_ax.set_visible(bool(focus))
        for artist in self.legend_artists:
            artist.set_visible(bool(focus))

        if self.canvas is not None:
            self.canvas.draw_idle()


def shorten(name, max_len=MAX_LABEL_LEN):
    """Cut long cuisine names so every label has a similar width."""
    return name if len(name) <= max_len else name[: max_len - 3] + "..."


def _snapshot(df, year=None):
    """
    One row per restaurant: its most recent inspection in `year` or earlier
    (df is sorted oldest to newest, so keep="last" is the latest one).
    """
    data = df if year is None else df[df["YEAR"] <= year]
    data = data.drop_duplicates(subset="CAMIS", keep="last")

    # >>> BORO == 0 FILTER #2 of 2 (comment out the next line to keep them) <<<
    data = data[data["BORO"].isin(BOROUGHS[1:])]  # removes the BORO == 0 rows
    return data


def compute_counts(df, borough="All", year=None):
    """
    Cuisine counts for the selection, largest first, plus the total number of
    restaurants.
    """
    data = _snapshot(df, year)
    if borough != "All":
        data = data[data["BORO"] == borough]
    return data["CUISINE DESCRIPTION"].value_counts(), len(data)


def compute_borough_stats(df, cuisine, year=None):
    """
    For one cuisine: a DataFrame indexed by the five boroughs with columns
    count (restaurants of that cuisine), total (all restaurants) and
    share (count / total).
    """
    data = _snapshot(df, year)
    boroughs = BOROUGHS[1:]
    total = data.groupby("BORO").size().reindex(boroughs, fill_value=0)
    count = (data[data["CUISINE DESCRIPTION"] == cuisine]
             .groupby("BORO").size().reindex(boroughs, fill_value=0))
    share = (count / total.where(total > 0)).fillna(0.0)
    return pd.DataFrame({"count": count, "total": total, "share": share})


def focus_order(stats, metric="share"):
    """Boroughs from highest to lowest on the chosen metric (ties: map order)."""
    return list(stats[metric].sort_values(ascending=False, kind="stable").index)


def draw_chart(fig, counts, total, borough="All", year=None, start=0, top_n=TOP_N):
    """
    Draw `top_n` bars (ranks start+1 ... start+top_n) onto `fig`, replacing
    whatever was on it. The layout is fixed (same margins, same bar slots,
    same bar thickness, same x-scale for every scroll position) so the chart
    doesn't jump around. If fewer cuisines remain, extra slots stay empty.
    """
    fig.clear()
    # Fixed margins instead of tight_layout, so the axes never move
    fig.subplots_adjust(left=0.30, right=0.95, top=0.88, bottom=0.16)
    ax = fig.subplots()

    year_text = "All years" if year is None else f"as of {year}"
    n = len(counts)
    visible = counts.iloc[start:start + top_n]

    if start == 0:
        title = f"Top {top_n} cuisine types: {borough}, {year_text}"
    else:
        title = (f"Cuisine types ranked {start + 1}-{start + len(visible)}: "
                 f"{borough}, {year_text}")
    ax.set_title(title, fontsize=13)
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

    positions = list(range(len(visible)))
    ax.barh(positions, visible.values, height=0.7, color=BAR_COLOR)

    ax.set_yticks(positions)
    ax.set_yticklabels(
        [f"{start + i + 1}. {shorten(name)}" for i, name in enumerate(visible.index)]
    )

    # Label each bar with its count and share of the selection
    top_value = counts.iloc[0]  # same scale at every scroll position
    for pos, value in zip(positions, visible.values):
        share = value / total
        share_text = "<0.1%" if share < 0.001 else f"{share:.1%}"
        ax.text(
            value + top_value * 0.01,
            pos,
            f"{value:,} ({share_text})",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, top_value * 1.3)  # room for the labels
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # no 0.5 restaurants

    hint = "Click a bar to focus on that cuisine"
    if n > top_n:
        hint = f"{n} cuisines in total - scroll for more  |  " + hint
    fig.text(0.95, 0.02, hint, ha="right", va="center", fontsize=8, color="#7A8794")
    return fig


def draw_focus_chart(fig, stats, cuisine, selected="All", year=None, metric="share"):
    """
    Cuisine focus mode: rank the five boroughs by how common `cuisine` is.
    Bar colors match the map (same fixed color scale); the selected borough's bar is outlined.
    """
    fig.clear()
    fig.subplots_adjust(left=0.30, right=0.95, top=0.88, bottom=0.16)
    ax = fig.subplots()

    year_text = "All years" if year is None else f"as of {year}"
    ax.set_title(f"{cuisine} restaurants by borough, {year_text}", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)

    slots = len(BOROUGHS) - 1  # five bars, always
    ax.set_ylim(-0.6, slots - 0.4)
    ax.invert_yaxis()

    if stats["count"].sum() == 0:
        ax.set_yticks([])
        ax.set_xticks([])
        ax.text(0.5, 0.5, f"No {cuisine} restaurants {year_text.lower()}",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        fig.text(0.95, 0.02, "Press Esc or Clear to leave cuisine focus",
                 ha="right", va="center", fontsize=8, color="#7A8794")
        return fig

    order = focus_order(stats, metric)
    values = stats[metric]
    vmax = values.max()  # only sets the bar lengths; colors use the fixed scale
    positions = list(range(len(order)))

    for pos, name in zip(positions, order):
        face, _ = focus_color(values[name], metric)
        is_selected = name == selected
        ax.barh(pos, values[name], height=0.7, color=face,
                edgecolor="#14202E" if is_selected else face,
                linewidth=2.2 if is_selected else 0)

        count, total, share = (stats.at[name, "count"], stats.at[name, "total"],
                               stats.at[name, "share"])
        if metric == "share":
            label = f"{share:.1%}  ({count:,} of {total:,})"
        else:
            label = f"{count:,}  ({share:.1%} of {total:,})"
        ax.text(values[name] + vmax * 0.01, pos, label, va="center", fontsize=9)

    ax.set_yticks(positions)
    ax.set_yticklabels(order)
    ax.set_xlim(0, vmax * 1.45)

    if metric == "share":
        ax.set_xlabel(f"Share of the borough's restaurants that are {cuisine}")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g}%"))
    else:
        ax.set_xlabel(f"Number of {cuisine} restaurants")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.text(0.95, 0.02,
             "Click a bar to select that borough  |  Esc or Clear to leave",
             ha="right", va="center", fontsize=8, color="#7A8794")
    return fig


def make_figure(df, borough="All", year=None, top_n=TOP_N, start=0,
                cuisine=None, metric="share"):
    """One-shot helper: returns a new Figure for the selection."""
    fig = Figure(figsize=(9, 5.5))
    if cuisine:
        stats = compute_borough_stats(df, cuisine, year)
        return draw_focus_chart(fig, stats, cuisine, borough, year, metric)
    counts, total = compute_counts(df, borough, year)
    return draw_chart(fig, counts, total, borough, year, start, top_n)


def build_panel(parent, df):
    """
    Build the interactive panel:
      - a clickable borough map on the left
      - the chart on the right (scroll with the wheel or scrollbar; it starts
        on the top 10 cuisines)
      - a year slider with an "All years" checkbox (greys out the slider)
      - cuisine focus: pick one cuisine by clicking a bar or typing its name
    df is only filtered here, never reloaded.
    Returns a ttk.Frame; the caller is responsible for packing it.
    """
    frame = ttk.Frame(parent)

    # ---------- row 1: year slider + "All years" ----------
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

    # ---------- row 2: cuisine focus ----------
    focus_row = ttk.Frame(frame)
    focus_row.pack(side="top", fill="x", padx=10, pady=(6, 0))

    cuisines = sorted(df["CUISINE DESCRIPTION"].unique())
    cuisine_var = tk.StringVar()
    metric_var = tk.StringVar(value="count")

    ttk.Label(focus_row, text="Cuisine focus (type a name, or click a bar):").pack(side="left")
    cuisine_box = ttk.Combobox(focus_row, textvariable=cuisine_var,
                               values=cuisines, width=30)
    cuisine_box.pack(side="left", padx=(5, 5))
    ttk.Button(focus_row, text="Clear", width=7,
               command=lambda: set_cuisine(None)).pack(side="left", padx=(0, 20))

    ttk.Label(focus_row, text="Show:").pack(side="left")
    count_button = ttk.Radiobutton(focus_row, text="Count", value="count",
                                   variable=metric_var, command=lambda: refresh())
    count_button.pack(side="left", padx=(5, 5))
    share_button = ttk.Radiobutton(focus_row, text="Share of borough", value="share",
                                   variable=metric_var, command=lambda: refresh())
    share_button.pack(side="left")

    # ---------- body: map | chart | scrollbar ----------
    body = ttk.Frame(frame)
    body.pack(side="top", fill="both", expand=True)

    state = {"last_key": None, "counts": None, "total": 0, "start": 0,
             "cuisine": None, "visible": [], "focus_order": []}

    borough_map = BoroughMap(on_select=lambda _name: refresh())
    map_canvas = FigureCanvasTkAgg(borough_map.fig, master=body)
    map_widget = map_canvas.get_tk_widget()
    map_widget.pack(side="left", fill="y", padx=(10, 0), pady=8)
    borough_map.attach(map_canvas, map_widget)
    map_canvas.draw()

    scrollbar = ttk.Scrollbar(body, orient="vertical")
    scrollbar.pack(side="right", fill="y", pady=8, padx=(0, 8))

    # One figure and one canvas, redrawn in place (no flicker)
    chart_fig = Figure(figsize=(9, 5.5))
    chart_canvas = FigureCanvasTkAgg(chart_fig, master=body)
    chart_widget = chart_canvas.get_tk_widget()
    chart_widget.pack(side="left", fill="both", expand=True)

    def current_year():
        return round(float(slider.get()))

    def max_start():
        return max(0, len(state["counts"]) - TOP_N)

    def set_scrollbar():
        n = len(state["counts"]) if state["counts"] is not None else 0
        if state["cuisine"] is None and n > TOP_N:
            scrollbar.state(["!disabled"])
            scrollbar.set(state["start"] / n, (state["start"] + TOP_N) / n)
        else:
            scrollbar.state(["disabled"])
            scrollbar.set(0, 1)

    def redraw_chart():
        """Normal mode: top-10 view (or whichever 10 we have scrolled to)."""
        year = None if all_years_var.get() else current_year()
        draw_chart(chart_fig, state["counts"], state["total"],
                   borough_map.selected, year, state["start"])
        state["visible"] = list(
            state["counts"].index[state["start"]:state["start"] + TOP_N])
        chart_canvas.draw_idle()
        set_scrollbar()

    def show_focus(year):
        """Focus mode: shade the map and rank the boroughs for one cuisine."""
        cuisine, metric = state["cuisine"], metric_var.get()
        stats = compute_borough_stats(df, cuisine, year)
        values = {b: float(stats.at[b, metric]) for b in stats.index}
        if metric == "share":
            texts = {b: f"{v:.1%}" for b, v in values.items()}
        else:
            texts = {b: f"{int(v):,}" for b, v in values.items()}
        borough_map.set_focus(cuisine, metric, values, texts)

        draw_focus_chart(chart_fig, stats, cuisine, borough_map.selected,
                         year, metric)
        state["focus_order"] = (focus_order(stats, metric)
                                if stats["count"].sum() > 0 else [])
        chart_canvas.draw_idle()
        set_scrollbar()

    def refresh():
        """Something changed: recompute and redraw what is needed."""
        year = None if all_years_var.get() else current_year()
        key = (borough_map.selected, year, state["cuisine"], metric_var.get())
        if key == state["last_key"]:  # nothing changed, skip redraw
            return
        state["last_key"] = key

        if state["cuisine"]:
            show_focus(year)
        else:
            borough_map.clear_focus()
            state["counts"], state["total"] = compute_counts(
                df, borough_map.selected, year)
            state["start"] = 0
            redraw_chart()

    def set_cuisine(name):
        """Enter cuisine focus mode for `name`, or leave it with None."""
        state["cuisine"] = name
        cuisine_var.set(name or "")
        cuisine_box.config(values=cuisines)
        for button in (share_button, count_button):
            button.state(["!disabled"] if name else ["disabled"])
        refresh()

    # ---------- scrolling (normal mode only) ----------
    def scroll_to(new_start):
        if state["cuisine"]:
            return
        new_start = min(max(0, int(new_start)), max_start())
        if new_start != state["start"]:
            state["start"] = new_start
            redraw_chart()

    def on_scrollbar(*args):
        if state["cuisine"]:
            return
        n = len(state["counts"])
        if args[0] == "moveto":
            scroll_to(round(float(args[1]) * n))
        elif args[0] == "scroll":
            amount = int(args[1])
            step = TOP_N if args[2] == "pages" else 1
            scroll_to(state["start"] + amount * step)

    def on_mousewheel(event):
        if getattr(event, "num", None) == 4:      # Linux wheel up
            direction = -1
        elif getattr(event, "num", None) == 5:    # Linux wheel down
            direction = 1
        else:                                     # Windows / macOS
            direction = -1 if event.delta > 0 else 1
        scroll_to(state["start"] + direction * 2)  # 2 bars per notch

    scrollbar.config(command=on_scrollbar)
    for widget in (chart_widget, scrollbar):
        widget.bind("<MouseWheel>", on_mousewheel)
        widget.bind("<Button-4>", on_mousewheel)
        widget.bind("<Button-5>", on_mousewheel)

    # ---------- clicking bars ----------
    def row_at(event):
        """Name on the bar row under the mouse (cuisine or borough), or None."""
        if not chart_fig.axes or event.inaxes is not chart_fig.axes[0]:
            return None
        if event.ydata is None:
            return None
        slot = int(round(event.ydata))
        if abs(event.ydata - slot) > 0.45:
            return None
        names = state["focus_order"] if state["cuisine"] else state["visible"]
        return names[slot] if 0 <= slot < len(names) else None

    def on_chart_click(event):
        name = row_at(event)
        if not name:
            return
        chart_widget.focus_set()
        if state["cuisine"]:  # focus mode: bars are boroughs
            borough_map.set_selected("All" if name == borough_map.selected else name)
        else:                 # normal mode: bars are cuisines
            set_cuisine(name)

    def on_chart_motion(event):
        chart_widget.config(cursor="hand2" if row_at(event) else "")

    chart_canvas.mpl_connect("button_press_event", on_chart_click)
    chart_canvas.mpl_connect("motion_notify_event", on_chart_motion)

    # ---------- cuisine search box ----------
    def on_type(event):
        if event.keysym in ("Return", "Escape", "Up", "Down", "Left", "Right", "Tab"):
            return
        text = cuisine_var.get().strip().lower()
        matches = [c for c in cuisines if text in c.lower()]
        cuisine_box.config(values=matches or cuisines)

    def on_enter(_event):
        text = cuisine_var.get().strip().lower()
        if not text:
            return
        exact = [c for c in cuisines if c.lower() == text]
        starts = [c for c in cuisines if c.lower().startswith(text)]
        contains = [c for c in cuisines if text in c.lower()]
        match = (exact or starts or contains or [None])[0]
        if match:
            set_cuisine(match)

    cuisine_box.bind("<KeyRelease>", on_type)
    cuisine_box.bind("<Return>", on_enter)
    cuisine_box.bind("<<ComboboxSelected>>", lambda _e: set_cuisine(cuisine_var.get()))
    for widget in (cuisine_box, chart_widget):
        widget.bind("<Escape>", lambda _e: set_cuisine(None))

    # ---------- year controls ----------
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
    set_cuisine(None)     # starts in normal mode (also draws the first chart)
    return frame


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Cuisine Distribution")
    data = load_data()
    build_panel(root, data).pack(fill="both", expand=True)
    root.mainloop()