"""
Distribution of cuisine types per borough (Nathan).

Place this file in the visualizations/ folder of the repo.

Run on its own:   python cuisine_distribution.py
Use in main app:  main.py calls prepare_data(raw_df) once, then
                  build_panel(parent, prepared_df).pack(fill="both", expand=True)

HOW IT WORKS
  * Click a borough on the small map to filter by it (click it again, or the
    water, for all boroughs).
  * The chart starts on the top 10 cuisines; scroll (wheel or scrollbar) for more.
  * Year: picking year Y shows every restaurant using its most recent
    inspection in year Y or earlier. "All years" uses each restaurant's latest
    inspection overall. The dataset only contains restaurants that are active
    today, so older years only show restaurants that survived to today.
  * CUISINE FOCUS: click a bar (or type in the search box) to pick one cuisine.
    The map then colors each borough by that cuisine's count (or share) on a
    fixed scale, and the chart ranks the five boroughs.
    Press Esc or "Clear" to leave focus mode. "Reset all" restores everything.
  * Borough and cuisine are SHARED with the other tabs (see shared_filters.py):
    pick one here and the other tabs follow, and the other way round.
"""

import functools
import glob
import io
import json
import math
import os
import tkinter as tk
from tkinter import ttk

import matplotlib
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from matplotlib import font_manager, transforms
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: F401

try:
    from visualizations import shared_filters
except ImportError:  # running this file directly from the visualizations folder
    import shared_filters

BOROUGHS = ["All", "Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]

TOP_N = 10          # always show exactly this many bar slots
MAX_LABEL_LEN = 26  # cuisine names longer than this get cut off with "..."

# Paths to the data, built from this file's location so it works from any folder
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
ALL_CSV = os.path.join(DATA_DIR, "all_inspections.csv")
PART1 = ALL_CSV + ".part1"
PART2 = ALL_CSV + ".part2"

COLUMNS = ["CAMIS", "BORO", "CUISINE DESCRIPTION", "INSPECTION DATE"]

# ----------------------------------------------------------------------
# Look and feel (one place to change colors and fonts)
# ----------------------------------------------------------------------
FOCUS_CMAP = matplotlib.colormaps["YlOrRd"]   # the color scale used in focus mode

BG = "#FFFFFF"            # background of the whole panel
INK = "#2B2622"           # main text
INK_SOFT = "#6F665F"      # secondary text
INK_FAINT = "#A39A93"     # hints and footers
ACCENT = to_hex(FOCUS_CMAP(0.60))        # bars and the selected borough
ACCENT_HOVER = to_hex(FOCUS_CMAP(0.30))  # borough under the mouse
MAP_BASE = "#EFEAE4"      # borough that is not selected
FOCUS_ZERO = "#E4DFDA"    # borough with none of the focused cuisine
OUTLINE = "#2B2622"       # outline of the selected borough in focus mode


_r, _g, _b = FOCUS_CMAP(0.60)[:3]
ACCENT_TEXT = "white" if (0.299 * _r + 0.587 * _g + 0.114 * _b) < 0.5 else INK


def _pick_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Arial", "DejaVu Sans"):
        if name in available:
            return name
    return "DejaVu Sans"


FONT = _pick_font()


def _with_font(func):
    """Draw with our font without touching matplotlib's global settings."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with matplotlib.rc_context({"font.family": FONT}):
            return func(*args, **kwargs)
    return wrapper


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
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
    """Cuisine counts for the selection, largest first, plus the restaurant total."""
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


def focus_order(stats, metric="count"):
    """Boroughs from highest to lowest on the chosen metric (ties: map order)."""
    return list(stats[metric].sort_values(ascending=False, kind="stable").index)


# ----------------------------------------------------------------------
# Fixed color scales for cuisine focus mode
# ----------------------------------------------------------------------
# They do NOT depend on the chosen cuisine, so the same color always means the
# same value (1.6% looks different from 25% for every cuisine). The caps come
# from the real data: the highest borough share of any cuisine is about 24%
# and the highest count about 2,400.
FOCUS_SCALES = {
    "share": {
        "norm": lambda v: math.sqrt(v / 0.25),  # square root keeps small shares apart
        # "norm": lambda v: v / 0.25,            # linear (before)
        "ticks": [(0, "0"), (0.01, "1%"), (0.05, "5%"), (0.10, "10%"),
                  (0.15, "15%"), (0.25, "25%+")],
        "title": "Share of the borough's restaurants",
        "caption": "Same scale for all cuisines (square root)  |  gray = none",
    },
    "count": {
         # --- AFTER: log scale (current) --- 
        "norm": lambda v: math.log1p(v) / math.log1p(2500),  # log: counts span 1 to 2,400
        "ticks": [(1, "1"), (10, "10"), (100, "100"), (1000, "1k"), (2500, "2.5k+")],
        "title": "Number of restaurants",
        "caption": "Same scale for all cuisines (log)  |  gray = none",

               
        # --- BEFORE: linear scale (comment the 3 lines above, uncomment these 3) ---
        # "norm": lambda v: v / 2500,
        # "ticks": [(0, "0"), (500, "500"), (1000, "1k"), (1500, "1.5k"), (2000, "2k"), (2500, "2.5k+")],
        # "title": "Number of restaurants",
        # "caption": "Same scale for all cuisines (linear)  |  gray = none",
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


# ----------------------------------------------------------------------
# Clickable borough map
# ----------------------------------------------------------------------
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
            rings.append(ring[::step])
        shapes[name] = rings
    return shapes


class BoroughMap:
    """
    A small matplotlib map of the five boroughs.
    Hover highlights a borough, click selects it. Clicking the selected
    borough again, or clicking the water, goes back to "All".
    Calls on_select(name) whenever the selection changes ("All" or a borough).

    Normal mode: the selected borough is filled with the accent color.
    Focus mode (set_focus): boroughs are colored by a value (e.g. how many
    Korean restaurants) on a fixed scale, and the selected borough gets a thick
    dark outline instead.
    """

    @_with_font
    def __init__(self, on_select, selected="All"):
        self.on_select = on_select
        self.selected = selected
        self.hovered = None
        self.focus = None  # None, or a dict describing the focus coloring
        self.canvas = None
        self.tk_widget = None

        self.shapes = load_borough_shapes()
        self.paths = {n: [Path(r) for r in rings]
                      for n, rings in self.shapes.items()}

        self.fig = Figure(figsize=(3.6, 4.3), facecolor=BG)
        self.ax = self.fig.add_axes([0.02, 0.21, 0.96, 0.66])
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
                                edgecolor="white", linewidth=0.9)
                self.ax.add_patch(patch)
                self.patches[name].append(patch)

            biggest = max(rings, key=lambda r: _ring_area_centroid(r)[0])
            _, (cx, cy) = _ring_area_centroid(biggest)
            dx, dy = LABEL_OFFSETS.get(name, (0.0, 0.0))
            self.base_text[name] = name.replace(" ", "\n")
            self.labels[name] = self.ax.text(
                cx + dx, cy + dy, self.base_text[name],
                ha="right" if name in OUTSIDE_LABELS else "center",
                va="center", fontsize=9, fontweight="bold", color=INK, zorder=5,
            )

        self.title = self.fig.text(0.5, 0.955, "", ha="center", va="center",
                                   fontsize=14, fontweight="bold", color=INK)
        self.subtitle = self.fig.text(0.5, 0.905, "", ha="center", va="center",
                                      fontsize=10, color=INK_SOFT)

        # Color legend (only visible in focus mode)
        self.legend_title = self.fig.text(0.5, 0.185, "", ha="center",
                                          va="center", fontsize=9,
                                          fontweight="bold", color=INK)
        self.legend_ax = self.fig.add_axes([0.15, 0.12, 0.7, 0.028])
        t = FOCUS_T_MIN + (1 - FOCUS_T_MIN) * np.linspace(0, 1, 100)
        self.legend_ax.imshow(FOCUS_CMAP(t)[None, :, :], aspect="auto",
                              extent=(0, 1, 0, 1))
        self.legend_ax.set_axis_off()
        self.legend_artists = []  # tick marks + tick labels, rebuilt per metric

        self.hint = self.fig.text(0.5, 0.04, "", ha="center", va="center",
                                  fontsize=9, color=INK_FAINT)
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

    def select_quietly(self, name):
        """Select a borough ("All" or a name) without calling on_select."""
        self.selected = name
        self.hovered = None
        self._restyle()

    def reset_selection(self):
        """Back to 'All boroughs' without calling on_select."""
        self.select_quietly("All")

    @_with_font
    def _draw_legend_ticks(self, metric):
        for artist in self.legend_artists:
            artist.remove()
        self.legend_artists = []
        scale = FOCUS_SCALES[metric]
        for value, label in scale["ticks"]:
            x = min(max(scale["norm"](value), 0.0), 1.0) if value > 0 else 0.0
            line = self.legend_ax.vlines(x, 0, 0.35, color="white", linewidth=1)
            text = self.legend_ax.text(x, -0.3, label, ha="center", va="top",
                                       fontsize=8, color=INK_SOFT)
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
                    edge, width, z = OUTLINE, 2.0, 3   # thick dark outline
                elif is_hovered:
                    edge, width, z = "#8A7F77", 1.8, 2
                else:
                    edge, width, z = "white", 0.9, 1
            else:
                face = (ACCENT if is_selected
                        else ACCENT_HOVER if is_hovered else MAP_BASE)
                edge, width, z = "white", 0.9, 1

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
                label.set_color("white" if focus else ACCENT_TEXT)
                label.set_path_effects([])
            else:
                label.set_color(INK)
                label.set_path_effects(
                    [path_effects.withStroke(linewidth=2.5, foreground="white")])

        shown = "All boroughs" if self.selected == "All" else self.selected
        self.title.set_text(shown)
        if focus:
            scale = FOCUS_SCALES[focus["metric"]]
            self.subtitle.set_text(f"Focus: {focus['cuisine']}")
            self.legend_title.set_text(scale["title"])
            self.hint.set_text(scale["caption"])
        else:
            self.subtitle.set_text("Click a borough to filter")
            self.legend_title.set_text("")
            self.hint.set_text("Click it again, or the water, to clear")
        self.legend_ax.set_visible(bool(focus))
        for artist in self.legend_artists:
            artist.set_visible(bool(focus))

        if self.canvas is not None:
            self.canvas.draw_idle()


# ----------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------
def shorten(name, max_len=MAX_LABEL_LEN):
    """Cut long cuisine names so every label has a similar width."""
    return name if len(name) <= max_len else name[: max_len - 3] + "..."


def _when_text(year):
    return "each restaurant's latest inspection" if year is None else f"as of {year}"


def _header(fig, title, subtitle):
    fig.text(0.02, 0.945, title, fontsize=16, fontweight="bold", color=INK,
             ha="left", va="center")
    fig.text(0.02, 0.885, subtitle, fontsize=10.5, color=INK_SOFT,
             ha="left", va="center")


def _footer(fig, text):
    fig.text(0.97, 0.035, text, ha="right", va="center", fontsize=9,
             color=INK_FAINT)


def _clean_axes(ax, slots):
    """Same empty frame for every chart: no box, no x-axis, fixed bar slots."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_ylim(-0.6, slots - 0.4)  # always the same y-range, slot 0 at the top
    ax.invert_yaxis()


def _message(fig, ax, text, subtext=""):
    ax.set_yticks([])
    ax.text(0.5, 0.54, text, ha="center", va="center", transform=ax.transAxes,
            fontsize=13, color=INK)
    if subtext:
        ax.text(0.5, 0.46, subtext, ha="center", va="center",
                transform=ax.transAxes, fontsize=10.5, color=INK_SOFT)


def _rank_labels(fig, ax, first_rank, count):
    """Small gray rank numbers in the left margin."""
    trans = transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for i in range(count):
        ax.text(0.025, i, str(first_rank + i), transform=trans, ha="left",
                va="center", fontsize=10, color=INK_FAINT)


def _value_label(ax, x, y, primary, secondary):
    """Bold main number with a lighter second part right after it."""
    first = ax.text(x, y, primary, ha="left", va="center", fontsize=10.5,
                    fontweight="bold", color=INK)
    ax.annotate(secondary, xy=(1, 0.5), xycoords=first, xytext=(6, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=10, color=INK_SOFT)


@_with_font
def draw_chart(fig, counts, total, borough="All", year=None, start=0, top_n=TOP_N):
    """
    Draw `top_n` bars (ranks start+1 ... start+top_n) onto `fig`, replacing
    whatever was on it. The layout is fixed (same margins, same bar slots,
    same bar thickness, same x-scale for every scroll position) so the chart
    doesn't jump around. If fewer cuisines remain, extra slots stay empty.
    """
    fig.clear()
    fig.set_facecolor(BG)
    fig.subplots_adjust(left=0.27, right=0.96, top=0.82, bottom=0.10)
    ax = fig.subplots()
    _clean_axes(ax, top_n)

    n = len(counts)
    visible = counts.iloc[start:start + top_n]
    place = "All boroughs" if borough == "All" else borough

    if start == 0:
        title = "Most common cuisines"
    else:
        title = f"Cuisines ranked {start + 1}\u2013{start + len(visible)}"
    _header(fig, title, f"{place}  \u00b7  {_when_text(year)}  \u00b7  {total:,} restaurants")

    if total == 0:
        _message(fig, ax, "No restaurants for this selection",
                 "Try another year or borough")
        return fig

    positions = list(range(len(visible)))
    ax.barh(positions, visible.values, height=0.62, color=ACCENT)

    ax.set_yticks(positions)
    ax.set_yticklabels([shorten(name) for name in visible.index],
                       fontsize=10.5, color=INK, fontfamily=FONT)
    _rank_labels(fig, ax, start + 1, len(visible))

    top_value = counts.iloc[0]  # same scale at every scroll position
    ax.set_xlim(0, top_value * 1.25)  # room for the labels
    for pos, value in zip(positions, visible.values):
        share = value / total
        share_text = "<0.1%" if share < 0.001 else f"{share:.1%}"
        _value_label(ax, value + top_value * 0.012, pos, f"{value:,}", share_text)

    hint = "Click a bar to focus on that cuisine"
    if n > top_n:
        hint = f"Scroll for more ({n} cuisines)  \u00b7  " + hint
    _footer(fig, hint)
    return fig


@_with_font
def draw_focus_chart(fig, stats, cuisine, selected="All", year=None, metric="count"):
    """
    Cuisine focus mode: rank the five boroughs by how common `cuisine` is.
    Bar colors match the map (same fixed color scale); the selected borough's
    bar is outlined.
    """
    fig.clear()
    fig.set_facecolor(BG)
    fig.subplots_adjust(left=0.27, right=0.96, top=0.82, bottom=0.10)
    ax = fig.subplots()
    slots = len(BOROUGHS) - 1  # five bars, always
    _clean_axes(ax, slots)

    if metric == "share":
        what = "Share of each borough's restaurants"
    else:
        what = f"Number of {cuisine} restaurants"
    _header(fig, f"Where is {cuisine} most common?",
            f"{what}  \u00b7  {_when_text(year)}")

    if stats["count"].sum() == 0:
        _message(fig, ax, f"No {cuisine} restaurants {_when_text(year)}",
                 "Try a later year")
        _footer(fig, "Press Esc or click Clear to go back")
        return fig

    order = focus_order(stats, metric)
    values = stats[metric]
    vmax = values.max()  # only sets the bar lengths; colors use the fixed scale
    positions = list(range(len(order)))

    for pos, name in zip(positions, order):
        face, _ = focus_color(values[name], metric)
        is_selected = name == selected
        ax.barh(pos, values[name], height=0.62, color=face,
                edgecolor=OUTLINE if is_selected else face,
                linewidth=2.0 if is_selected else 0)

        count, total, share = (stats.at[name, "count"], stats.at[name, "total"],
                               stats.at[name, "share"])
        if metric == "share":
            primary, secondary = f"{share:.1%}", f"{count:,} of {total:,}"
        else:
            primary, secondary = f"{count:,}", f"{share:.1%} of {total:,}"
        _value_label(ax, values[name] + vmax * 0.012, pos, primary, secondary)

    ax.set_yticks(positions)
    ax.set_yticklabels(order, fontsize=10.5, color=INK, fontfamily=FONT)
    for label in ax.get_yticklabels():
        if label.get_text() == selected:
            label.set_fontweight("bold")
    _rank_labels(fig, ax, 1, len(order))
    ax.set_xlim(0, vmax * 1.6)

    _footer(fig, "Click a bar to highlight that borough  \u00b7  Esc or Clear to go back")
    return fig


def make_figure(df, borough="All", year=None, top_n=TOP_N, start=0,
                cuisine=None, metric="count"):
    """One-shot helper: returns a new Figure for the selection."""
    fig = Figure(figsize=(9, 5.5), facecolor=BG)
    if cuisine:
        stats = compute_borough_stats(df, cuisine, year)
        return draw_focus_chart(fig, stats, cuisine, borough, year, metric)
    counts, total = compute_counts(df, borough, year)
    return draw_chart(fig, counts, total, borough, year, start, top_n)


# ----------------------------------------------------------------------
# The interactive panel
# ----------------------------------------------------------------------
def _setup_styles(parent):
    """Custom ttk styles (names start with Cz.) so other tabs are not affected."""
    try:
        style = ttk.Style(parent)
        style.configure("Cz.TFrame", background=BG)
        style.configure("Cz.TLabel", background=BG, foreground=INK,
                        font=(FONT, 10))
        style.configure("CzTitle.TLabel", background=BG, foreground=INK,
                        font=(FONT, 17, "bold"))
        style.configure("CzHint.TLabel", background=BG, foreground=INK_SOFT,
                        font=(FONT, 10))
        style.configure("CzYear.TLabel", background=BG, foreground=INK,
                        font=(FONT, 12, "bold"))
        style.configure("Cz.TLabelframe", background=BG)
        style.configure("Cz.TLabelframe.Label", background=BG,
                        foreground=INK_SOFT, font=(FONT, 9, "bold"))
        style.configure("Cz.TCheckbutton", background=BG, foreground=INK,
                        font=(FONT, 10))
        style.configure("Cz.TRadiobutton", background=BG, foreground=INK,
                        font=(FONT, 10))
        style.configure("Cz.Horizontal.TScale", background=BG)
        style.configure("Cz.TButton", font=(FONT, 10))
    except tk.TclError:
        pass  # worst case: default look


def build_panel(parent, df):
    """
    Build the interactive panel:
      - a title, a one-line "how to use" hint and a "Reset all" button
      - a year slider with an "All years" checkbox (greys out the slider)
      - cuisine focus: pick one cuisine by clicking a bar or typing its name
      - a clickable borough map on the left and the chart on the right
        (scroll with the wheel or scrollbar; it starts on the top 10)
    df is only filtered here, never reloaded.
    Returns a ttk.Frame; the caller is responsible for packing it.
    """
    _setup_styles(parent)
    frame = ttk.Frame(parent, style="Cz.TFrame")

    # ---------- header ----------
    header = ttk.Frame(frame, style="Cz.TFrame")
    header.pack(side="top", fill="x", padx=16, pady=(12, 0))
    ttk.Label(header, text="Cuisine distribution",
              style="CzTitle.TLabel").pack(side="left")
    ttk.Button(header, text="Reset all", style="Cz.TButton",
               command=lambda: reset_all()).pack(side="right")

    ttk.Label(
        frame,
        text=("Click a borough on the map to filter   \u00b7   "
              "Click a bar to focus on one cuisine   \u00b7   "
              "Move the year slider to look back in time"),
        style="CzHint.TLabel",
    ).pack(side="top", anchor="w", padx=16, pady=(2, 8))

    # ---------- controls: year | cuisine focus ----------
    controls = ttk.Frame(frame, style="Cz.TFrame")
    controls.pack(side="top", fill="x", padx=16)

    year_box = ttk.LabelFrame(controls, text="YEAR", style="Cz.TLabelframe",
                              padding=(12, 4, 12, 8))
    year_box.pack(side="left", padx=(0, 14))

    min_year = int(df["YEAR"].min())
    max_year = int(df["YEAR"].max())

    slider = ttk.Scale(year_box, from_=min_year, to=max_year,
                       orient="horizontal", length=230,
                       style="Cz.Horizontal.TScale")
    slider.set(max_year)
    slider.pack(side="left")

    year_label = ttk.Label(year_box, text=str(max_year), width=5,
                           style="CzYear.TLabel")
    year_label.pack(side="left", padx=(8, 8))

    all_years_var = tk.BooleanVar(value=True)  # checked by default
    ttk.Checkbutton(
        year_box, text="All years", variable=all_years_var,
        style="Cz.TCheckbutton", command=lambda: on_all_years_toggle(),
    ).pack(side="left")

    focus_box = ttk.LabelFrame(controls, text="CUISINE FOCUS (OPTIONAL)",
                               style="Cz.TLabelframe", padding=(12, 4, 12, 8))
    focus_box.pack(side="left")

    cuisines = sorted(df["CUISINE DESCRIPTION"].unique())
    cuisine_var = tk.StringVar()
    metric_var = tk.StringVar(value="count")

    ttk.Label(focus_box, text="Search:", style="Cz.TLabel").pack(side="left")
    cuisine_box = ttk.Combobox(focus_box, textvariable=cuisine_var,
                               values=cuisines, width=26)
    cuisine_box.pack(side="left", padx=(6, 6))
    ttk.Button(focus_box, text="Clear", width=7, style="Cz.TButton",
               command=lambda: set_cuisine(None)).pack(side="left", padx=(0, 16))

    ttk.Label(focus_box, text="Show:", style="Cz.TLabel").pack(side="left")
    count_button = ttk.Radiobutton(focus_box, text="Count", value="count",
                                   variable=metric_var, style="Cz.TRadiobutton",
                                   command=lambda: refresh())
    count_button.pack(side="left", padx=(6, 6))
    share_button = ttk.Radiobutton(focus_box, text="Share of borough", value="share",
                                   variable=metric_var, style="Cz.TRadiobutton",
                                   command=lambda: refresh())
    share_button.pack(side="left")

    # ---------- body: map | chart | scrollbar ----------
    body = ttk.Frame(frame, style="Cz.TFrame")
    body.pack(side="top", fill="both", expand=True, pady=(8, 0))

    state = {"last_key": None, "counts": None, "total": 0, "start": 0,
             "cuisine": None, "visible": [], "focus_order": []}

    shared = shared_filters.filters
    token = object()  # marks changes made by this tab

    def on_borough_picked(name):
        shared.set(borough=None if name == "All" else name, source=token)
        refresh()

    borough_map = BoroughMap(on_select=on_borough_picked,
                             selected=shared.borough or "All")
    map_canvas = FigureCanvasTkAgg(borough_map.fig, master=body)
    map_widget = map_canvas.get_tk_widget()
    map_widget.pack(side="left", fill="y", padx=(16, 0), pady=8)
    borough_map.attach(map_canvas, map_widget)
    map_canvas.draw()

    scrollbar = ttk.Scrollbar(body, orient="vertical")
    scrollbar.pack(side="right", fill="y", pady=8, padx=(0, 10))

    # One figure and one canvas, redrawn in place (no flicker)
    chart_fig = Figure(figsize=(9, 5.5), facecolor=BG)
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
        """Focus mode: color the map and rank the boroughs for one cuisine."""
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

    def set_cuisine(name, publish=True):
        """Enter cuisine focus mode for `name`, or leave it with None."""
        if publish:
            shared.set(cuisine=name, source=token)
        state["cuisine"] = name
        cuisine_var.set(name or "")
        cuisine_box.config(values=cuisines)
        for button in (share_button, count_button):
            button.state(["!disabled"] if name else ["disabled"])
        refresh()

    def reset_all():
        """Back to the starting view: all boroughs, all years, no cuisine."""
        shared.set(borough=None, source=token)
        borough_map.reset_selection()
        all_years_var.set(True)
        slider.set(max_year)
        year_label.config(text=str(max_year))
        update_slider_look()
        metric_var.set("count")
        set_cuisine(None)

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
            year_label.config(foreground=INK_FAINT)
        else:
            slider.state(["!disabled"])
            year_label.config(foreground=INK)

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

    def apply_shared():
        """Another tab changed the borough or cuisine: follow it."""
        borough_map.select_quietly(shared.borough or "All")
        set_cuisine(shared.cuisine, publish=False)

    shared_filters.link(frame, apply_shared, token)

    update_slider_look()  # starts greyed out because "All years" is checked
    # Start from whatever the other tabs have selected (also draws the first chart)
    set_cuisine(shared.cuisine, publish=False)
    return frame


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Cuisine Distribution")
    root.geometry("1250x760")
    data = load_data()
    build_panel(root, data).pack(fill="both", expand=True)
    root.mainloop()