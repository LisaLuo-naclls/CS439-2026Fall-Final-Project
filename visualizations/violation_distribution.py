"""NYC restaurant food safety violations

Integrated use (Tkinter app):
    from visualizations import violation_distribution
    panel = violation_distribution.build_panel(tab_frame)  # loads full history
    panel.pack(fill="both", expand=True)

Or load once in the main app:
    violations_df = violation_distribution.load_data()
    panel = violation_distribution.build_panel(tab_frame, violations_df)

Run separately:
    python -m visualizations.violation_distribution

This module needs all violation records, not recent_inspections.csv
"""

from __future__ import annotations

import io
import re
import textwrap
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from data.inspection_data import DATA_DIR, load_inspection_data

try:
    from visualizations import shared_filters
except ImportError:  # running this file directly from the visualizations folder
    import shared_filters


REQUIRED = [
    "CAMIS", "BORO", "INSPECTION DATE", "INSPECTION TYPE",
    "VIOLATION CODE", "VIOLATION DESCRIPTION", "CRITICAL FLAG",
    "CUISINE DESCRIPTION",
]
BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
SEVERITIES = ["Critical", "Not Critical"]
TOP_N = 10

BACKGROUND = "#F5F7F9"
WHITE = "#FFFFFF"
TEXT = "#203040"
MUTED = "#637483"
BORDER = "#DFE6EB"
CRITICAL_COLOR = "#CC6B4E"
NONCRITICAL_COLOR = "#4385A5"
ACCENT = "#217C82"

# These are short display labels, not official violation descriptions.
# The authoritative description comes directly from the dataset on selection.
SHORT_NAMES = {
    "10F": "Nonfood surfaces",
    "08A": "Pest conditions",
    "06C": "Food protection",
    "10B": "Plumbing",
    "02G": "Cold holding",
    "06D": "Food surfaces",
    "02B": "Hot holding",
    "04L": "Mice",
    "04N": "Flies / pests",
    "04A": "Certification",
    "10G": "Dishwashing",
    "04H": "Contamination or disposal",
    "05D": "Handwashing facilities",
    "06F": "Wiping cloth handling",
    "06E": "Utensil handling",
    "04M": "Roaches",
    "08C": "Pesticide storage or use",
    "06A": "Personal hygiene",
    "09C": "Food contact surfaces",
    "10H": "Single use items",
    "09B": "Thawing procedures",
    "04K": "Rats",
}


def prepare_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return ONE row per unique violation citation in an inspection.

    Deduplicate on restaurant + date + inspection type + violation code,
    not restaurant only (one inspection can contain several violations).
    Leave no code/no violation rows out of the violation focused analysis.
    A separate Restaurant metric counts distinct CAMIS for each code.
    """
    missing = sorted(set(REQUIRED) - set(raw_df.columns))
    if missing:
        raise ValueError(
            "The violation panel needs the full inspection dataset. "
            f"Missing columns: {', '.join(missing)}. "
            "Do not pass recent_inspections.csv or the cuisine only DataFrame."
        )

    df = raw_df[REQUIRED].copy()
    df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
    df["VIOLATION CODE"] = df["VIOLATION CODE"].astype("string").str.strip()
    df["CRITICAL FLAG"] = df["CRITICAL FLAG"].astype("string").str.strip()
    df["CUISINE DESCRIPTION"] = df["CUISINE DESCRIPTION"].astype("string").str.strip()
    df["VIOLATION DESCRIPTION"] = df["VIOLATION DESCRIPTION"].fillna("").astype(str)
    df = df[
        df["CAMIS"].notna()
        & df["INSPECTION DATE"].ge(pd.Timestamp("2010-07-27"))
        & df["BORO"].isin(BOROUGHS)
        & df["VIOLATION CODE"].notna()
        & df["VIOLATION CODE"].ne("")
        & df["CRITICAL FLAG"].isin(SEVERITIES)
    ].copy()

    # Remove genuinely repeated citation records, while preserving all
    # different violations on a single restaurant's inspection date.
    df = df.drop_duplicates(
        subset=["CAMIS", "INSPECTION DATE", "INSPECTION TYPE", "VIOLATION CODE"]
    ).reset_index(drop=True)
    df["YEAR"] = df["INSPECTION DATE"].dt.year
    return df


def load_data(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Load and clean the complete inspection history once."""
    return prepare_data(load_inspection_data(data_dir))


def filter_data(
    df: pd.DataFrame,
    borough: str = "All boroughs",
    year: int | None = None,
    severity: str = "Both",
    cuisine: str = "All cuisines",
) -> pd.DataFrame:
    """Apply filters to records."""
    mask = pd.Series(True, index=df.index)
    if borough != "All boroughs":
        mask &= df["BORO"].eq(borough)
    if cuisine != "All cuisines":
        mask &= df["CUISINE DESCRIPTION"].eq(cuisine).fillna(False).astype(bool)
    if year is not None:
        mask &= df["YEAR"].eq(year)
    if severity != "Both":
        mask &= df["CRITICAL FLAG"].eq(severity)
    return df.loc[mask]


def count_by_code(df: pd.DataFrame, measure: str = "Citations") -> pd.Series:
    """Counts per code; 'Restaurants' never double counts CAMIS for a code."""
    if measure == "Restaurants":
        return df.groupby("VIOLATION CODE")["CAMIS"].nunique().sort_values(ascending=False)
    if measure == "Citations":
        return df.groupby("VIOLATION CODE").size().sort_values(ascending=False)
    raise ValueError("measure must be 'Citations' or 'Restaurants'")


def borough_comparison(
    df: pd.DataFrame, codes: list[str], measure: str = "Citations"
) -> np.ndarray:
    """Return percentage grid: rows = codes, columns = NYC boroughs.

    Citations: count of this code / all counted citations in the borough.
    Restaurants: restaurants with this code / restaurants with any counted
    citation in the borough. Each code's share has its own numerator, so
    percentages in a column need NOT add up to 100% in Restaurants mode.
    """
    # No eligible records means the percentage is undefined, not zero.
    out = np.full((len(codes), len(BOROUGHS)), np.nan, dtype=float)
    for j, borough in enumerate(BOROUGHS):
        part = df[df["BORO"].eq(borough)]
        denominator = part["CAMIS"].nunique() if measure == "Restaurants" else len(part)
        if denominator == 0:
            continue
        counts = count_by_code(part, measure)
        for i, code in enumerate(codes):
            out[i, j] = 100.0 * int(counts.get(code, 0)) / denominator
    return out


def descriptions_for_codes(df: pd.DataFrame) -> dict[str, str]:
    """Most frequent original wording for each violation code.

    NYC wording can change across years. This is an example official wording
    from the loaded records, not a guarantee of one unchanging definition.
    """
    nonempty = df[df["VIOLATION DESCRIPTION"].str.strip().ne("")]
    if nonempty.empty:
        return {}
    counts = (
        nonempty.groupby(["VIOLATION CODE", "VIOLATION DESCRIPTION"])
        .size().reset_index(name="n")
        .sort_values(["VIOLATION CODE", "n"], ascending=[True, False])
    )
    return (
        counts.drop_duplicates("VIOLATION CODE")
        .set_index("VIOLATION CODE")["VIOLATION DESCRIPTION"]
        .to_dict()
    )


def severity_for_codes(df: pd.DataFrame) -> dict[str, str]:
    counts = (
        df.groupby(["VIOLATION CODE", "CRITICAL FLAG"]).size()
        .reset_index(name="n").sort_values("n", ascending=False)
    )
    return counts.drop_duplicates("VIOLATION CODE").set_index("VIOLATION CODE")["CRITICAL FLAG"].to_dict()


def short_label(code: str, descriptions: dict[str, str]) -> str:
    readable = SHORT_NAMES.get(code)
    if not readable:
        description = re.sub(r"\s+", " ", descriptions.get(code, "Other violation")).strip()
        readable = textwrap.shorten(description.replace("-", " "), width=28, placeholder="…")
    return f"{code}  {readable}"


def draw_bar_chart(
    fig: Figure,
    counts: pd.Series,
    severity_lookup: dict[str, str],
    descriptions: dict[str, str],
    measure: str,
) -> tuple[object, dict]:
    fig.clear()
    fig.patch.set_facecolor(WHITE)
    ax = fig.add_axes([0.35, 0.18, 0.62, 0.72])
    ax.set_facecolor(WHITE)

    top = counts.head(TOP_N)
    ax.set_title("Most common violations", fontsize=11.5, fontweight="semibold",
                 color=TEXT, loc="left", pad=13)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0, pad=8)
    ax.tick_params(axis="y", colors=TEXT, labelsize=9.3, length=0, pad=8)
    ax.grid(axis="x", color="#EBF0F3", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Recorded citations" if measure == "Citations"
                  else "Restaurants with this violation",
                  fontsize=9, color=MUTED, labelpad=10)
    ax.set_ylabel("Violation type", fontsize=9, color=MUTED)
    ax.yaxis.set_label_coords(-0.51, 0.50)

    if top.empty:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, "No recorded violations match these filters.",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=11, color=MUTED)
        return ax, {}

    codes = top.index.tolist()
    values = top.to_numpy()
    colors = [CRITICAL_COLOR if severity_lookup.get(c) == "Critical"
              else NONCRITICAL_COLOR for c in codes]
    bars = ax.barh(
        np.arange(len(codes)), values, height=0.66, color=colors,
        edgecolor="none", zorder=2,
    )
    ax.set_yticks(np.arange(len(codes)), [short_label(c, descriptions) for c in codes])
    ax.set_ylim(-0.7, max(TOP_N - 0.4, len(codes) - 0.3))
    ax.invert_yaxis()
    max_count = int(values.max())
    ax.set_xlim(0, max(1, max_count * 1.20))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda n, _pos: f"{n:,.0f}"))

    hoverable = {}
    for rect, code, val in zip(bars, codes, values):
        ax.text(
            float(val) + max_count * 0.012,
            rect.get_y() + rect.get_height() / 2,
            f"{val:,}", ha="left", va="center", fontsize=9,
            fontweight="medium", color=TEXT,
        )
        hoverable[rect] = code

    handles = [
        Patch(color=CRITICAL_COLOR, label="Critical"),
        Patch(color=NONCRITICAL_COLOR, label="Not critical"),
    ]

    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.96),
               frameon=False, ncol=2, fontsize=8.1, labelcolor=MUTED)
    return ax, hoverable


def draw_heatmap(fig: Figure, grid: np.ndarray, codes: list[str], measure: str):
    """Draw per borough normalized heatmap and return its axes for hover."""
    fig.clear()
    fig.patch.set_facecolor(WHITE)
    ax = fig.add_axes([0.15, 0.23, 0.82, 0.64])
    ax.set_facecolor(WHITE)
    ax.set_title("Violation share by borough (%)", fontsize=11.5,
                 fontweight="semibold", color=TEXT, loc="left", pad=13)
    ax.set_xlabel("Borough", fontsize=9, color=MUTED, labelpad=11)
    ax.set_ylabel("Violation code", fontsize=9, color=MUTED)
    ax.yaxis.set_label_coords(-0.145, 0.50)

    if not codes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, "No data for this selection",
                ha="center", va="center", transform=ax.transAxes, color=MUTED)
        return ax

    valid = grid[np.isfinite(grid)]
    max_value = float(valid.max()) if valid.size else 0.0
    cmap = matplotlib.colormaps["YlGnBu"].copy()
    cmap.set_bad("#E7EBEF")
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, aspect="auto", vmin=0,
              vmax=max(1.0, max_value))
    ax.set_xticks(range(len(BOROUGHS)), ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Is."])
    ax.tick_params(axis="x", labelrotation=30, labelsize=8.8,
                   colors=TEXT, length=0, pad=10)
    ax.set_yticks(range(len(codes)), codes)
    ax.tick_params(axis="y", labelsize=9.2, colors=TEXT, length=0, pad=10)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            val = grid[i, j]
            missing = not np.isfinite(val)
            ink = WHITE if not missing and val > max_value * 0.60 else TEXT
            label = "N/A" if missing else f"{val:.1f}%"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=8.5, color=ink, fontweight="medium")
    ax.set_xticks(np.arange(-0.5, len(BOROUGHS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(codes), 1), minor=True)
    ax.grid(which="minor", color=WHITE, linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def build_panel(parent, df: pd.DataFrame | None = None):
    """Build and return a self contained Tkinter panel for a ttk.Notebook tab.

    Calling build_panel(parent) automatically loads the full violation history.
    Passing df is supported, but it must contain all required columns.
    """
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    if df is None:
        data = load_data()
    elif "YEAR" in df.columns and all(col in df.columns for col in REQUIRED):
        data = df
    else:
        data = prepare_data(df)

    descriptions = descriptions_for_codes(data)
    severities = severity_for_codes(data)
    all_years = sorted(data["YEAR"].unique().tolist(), reverse=True)
    cuisines = sorted((c for c in data["CUISINE DESCRIPTION"].dropna().unique() if c),
                      key=str.casefold)

    frame = tk.Frame(parent, bg=BACKGROUND, padx=18, pady=15)

    header = tk.Frame(frame, bg=BACKGROUND)
    header.pack(fill="x", pady=(0, 12))
    tk.Label(header, text="NYC restaurant inspection violations", bg=BACKGROUND,
             fg=TEXT, font=("Helvetica", 20, "bold"), anchor="w").pack(anchor="w")
    
    latest_date = data["INSPECTION DATE"].max()

    filters = tk.Frame(frame, bg=WHITE, highlightbackground=BORDER,
                       highlightthickness=1, padx=14, pady=11)
    filters.pack(fill="x", pady=(0, 12))

    selections = {}

    def add_dropdown(name, choices, width):
        col = tk.Frame(filters, bg=WHITE)
        col.pack(side="left", padx=(0, 16))
        tk.Label(col, text=name.upper(), bg=WHITE, fg=MUTED,
                 font=("Helvetica", 8, "bold")).pack(anchor="w", pady=(0, 4))
        var = tk.StringVar(value=choices[0])
        menu = ttk.Combobox(col, textvariable=var, values=choices,
                            width=width, state="readonly")
        menu.pack(anchor="w")
        selections[name] = var
        return menu

    borough_cb = add_dropdown("Borough", ["All boroughs"] + BOROUGHS, 15)
    cuisine_cb = add_dropdown("Cuisine", ["All cuisines"] + cuisines, 24)
    year_cb = add_dropdown("Inspection year", ["All available"] + [str(y) for y in all_years], 14)
    severity_cb = add_dropdown("Severity", ["Both"] + SEVERITIES, 13)
    metric_cb = add_dropdown("Count", ["Citations", "Restaurants"], 12)

    stats = tk.Frame(frame, bg=BACKGROUND)
    stats.pack(fill="x", pady=(0, 12))
    stats.grid_columnconfigure((0, 1, 2), weight=1)
    stat_vars = [tk.StringVar(value="—") for _ in range(3)]
    stat_names = ["Violation citations", "Restaurants with violations", "Violation types"]
    for i, (label, var) in enumerate(zip(stat_names, stat_vars)):
        card = tk.Frame(stats, bg=WHITE, highlightbackground=BORDER,
                        highlightthickness=1, padx=16, pady=9)
        card.grid(row=0, column=i, sticky="nsew", padx=(0, 10 if i < 2 else 0))
        tk.Label(card, text=label, bg=WHITE, fg=MUTED,
                 font=("Helvetica", 9)).pack(anchor="w")
        tk.Label(card, textvariable=var, bg=WHITE, fg=TEXT,
                 font=("Helvetica", 20, "bold")).pack(anchor="w", pady=(2, 0))

    plots = tk.Frame(frame, bg=BACKGROUND)
    plots.grid_columnconfigure(0, weight=6)
    plots.grid_columnconfigure(1, weight=5)
    plots.grid_rowconfigure(0, weight=1)

    left = tk.Frame(plots, bg=WHITE, highlightbackground=BORDER,
                    highlightcolor=BORDER, highlightthickness=1)
    right = tk.Frame(plots, bg=WHITE, highlightbackground=BORDER,
                     highlightcolor=BORDER, highlightthickness=1)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
    right.grid(row=0, column=1, sticky="nsew")

    if pd.notna(latest_date):
        try:
            date_note = f"{latest_date.strftime('%B')} {latest_date.day}, {latest_date.year}"
        except Exception:
            date_note = "the latest available inspection"
    else:
        date_note = "the latest available inspection"
    source_note = tk.Label(
        frame,
        text=(f"Source: NYC DOHMH inspection records through {date_note}. "
              "Charts include recorded violations, not every NYC restaurant."),
        bg=BACKGROUND, fg=MUTED, font=("Helvetica", 9), anchor="w",
    )
    source_note.pack(side="bottom", fill="x", pady=(3, 0))
    plots.pack(fill="both", expand=True, pady=(0, 4))

    chart_dpi = 144
    bar_fig = Figure(figsize=(7.1, 3.7), dpi=chart_dpi, facecolor=WHITE)
    heat_fig = Figure(figsize=(5.8, 3.7), dpi=chart_dpi, facecolor=WHITE)
    bar_canvas = FigureCanvasTkAgg(bar_fig, master=left)
    heat_canvas = FigureCanvasTkAgg(heat_fig, master=right)
    bar_canvas.get_tk_widget().pack(fill="both", expand=True, padx=5, pady=5)
    heat_canvas.get_tk_widget().pack(fill="both", expand=True, padx=5, pady=5)

    class HoverCard:
        """Native tooltip that lives inside one chart panel.
        """

        def __init__(self, host):
            self.host = host
            self.key = None
            self.card = tk.Frame(
                host, bg=WHITE, highlightbackground=BORDER,
                highlightthickness=1, padx=12, pady=10,
            )
            self.title = tk.Label(
                self.card, bg=WHITE, fg=TEXT, font=("Helvetica", 10, "bold"),
                anchor="w", justify="left",
            )
            self.title.pack(anchor="w", fill="x", pady=(0, 4))
            self.description = tk.Label(
                self.card, bg=WHITE, fg=TEXT, font=("Helvetica", 9),
                anchor="w", justify="left", wraplength=295,
            )
            self.description.pack(anchor="w", fill="x")
            self.note = tk.Label(
                self.card, bg=WHITE, fg=MUTED, font=("Helvetica", 9),
                anchor="w", justify="left", wraplength=295,
            )
            self.note.pack(anchor="w", fill="x", pady=(7, 0))
            for widget in (self.card, self.title, self.description, self.note):
                widget.bind("<Enter>", self.hide, add="+")

        def show(self, key, heading, description, note):
            if key != self.key:
                self.key = key
                self.title.configure(text=heading)
                self.description.configure(text=description)
                self.note.configure(text=note)
                self.card.update_idletasks()

            width = self.card.winfo_reqwidth()
            height = self.card.winfo_reqheight()
            host_width = self.host.winfo_width()
            host_height = self.host.winfo_height()
            mouse_x = self.host.winfo_pointerx() - self.host.winfo_rootx()
            mouse_y = self.host.winfo_pointery() - self.host.winfo_rooty()
            gap = 16
            margin = 8
            x = mouse_x + gap
            y = mouse_y + gap
            if x + width + margin > host_width:
                x = mouse_x - width - gap
            if y + height + margin > host_height:
                y = mouse_y - height - gap
            x = max(margin, min(x, max(margin, host_width - width - margin)))
            y = max(margin, min(y, max(margin, host_height - height - margin)))
            self.card.place(x=x, y=y)
            self.card.lift()

        def hide(self, *_event):
            self.key = None
            self.card.place_forget()

        def close(self, *_event):
            self.hide()
            self.card.destroy()

    bar_hover = HoverCard(left)
    heat_hover = HoverCard(right)

    state = {
        "bar_ax": None,
        "bars": {},
        "heat_ax": None,
        "heat_codes": [],
        "grid": np.zeros((0, 0)),
        "measure": "Citations",
        "code_metrics": pd.DataFrame(),
        "borough_code_metrics": pd.DataFrame(),
        "borough_totals": pd.DataFrame(),
    }

    def refresh():
        """One function updates all views when any dropdown changes."""
        bar_hover.hide()
        heat_hover.hide()
        borough = selections["Borough"].get()
        year_text = selections["Inspection year"].get()
        year = None if year_text == "All available" else int(year_text)
        severity = selections["Severity"].get()
        measure = selections["Count"].get()
        cuisine = selections["Cuisine"].get()
        subset = filter_data(data, borough=borough, year=year,
                             severity=severity, cuisine=cuisine)
        citywide = filter_data(data, year=year, severity=severity, cuisine=cuisine)
        counts = count_by_code(subset, measure)
        stat_vars[0].set(f"{len(subset):,}")
        stat_vars[1].set(f"{subset['CAMIS'].nunique():,}")
        stat_vars[2].set(f"{subset['VIOLATION CODE'].nunique():,}")
        state["measure"] = measure
        state["code_metrics"] = subset.groupby("VIOLATION CODE").agg(
            citations=("CAMIS", "size"), restaurants=("CAMIS", "nunique")
        )
        state["borough_code_metrics"] = citywide.groupby(
            ["BORO", "VIOLATION CODE"]
        ).agg(citations=("CAMIS", "size"), restaurants=("CAMIS", "nunique"))
        state["borough_totals"] = citywide.groupby("BORO").agg(
            citations=("CAMIS", "size"), restaurants=("CAMIS", "nunique")
        )

        top_codes = counts.head(TOP_N).index.tolist()
        state["bar_ax"], state["bars"] = draw_bar_chart(
            bar_fig, counts, severities, descriptions, measure
        )
        state["heat_codes"] = top_codes[:6]
        state["grid"] = borough_comparison(citywide, state["heat_codes"], measure)
        state["heat_ax"] = draw_heatmap(
            heat_fig, state["grid"], state["heat_codes"], measure
        )
        bar_canvas.draw_idle()
        heat_canvas.draw_idle()

    def full_description(code):
        return re.sub(r"\s+", " ", descriptions.get(
            code, "No description available in the dataset."
        )).strip()

    def code_heading(code):
        return f"{code} · {SHORT_NAMES.get(code, 'Violation code')}"

    def on_bar_hover(event):
        if event.inaxes is not state["bar_ax"]:
            bar_hover.hide()
            return
        for bar, code in state["bars"].items():
            if bar.contains(event)[0]:
                metrics = state["code_metrics"].loc[code]
                note = (
                    f"{severities.get(code, 'Unclassified')}  ·  "
                    f"{int(metrics['citations']):,} citations  ·  "
                    f"{int(metrics['restaurants']):,} restaurants"
                )
                bar_hover.show(
                    ("bar", code), code_heading(code), full_description(code), note
                )
                return
        bar_hover.hide()

    def on_heat_hover(event):
        codes = state["heat_codes"]
        if (event.inaxes is not state["heat_ax"] or event.xdata is None
                or event.ydata is None or not codes):
            heat_hover.hide()
            return
        j = int(np.floor(event.xdata + 0.5))
        i = int(np.floor(event.ydata + 0.5))
        if (not (0 <= i < len(codes) and 0 <= j < len(BOROUGHS))
                or abs(event.xdata - j) > 0.47
                or abs(event.ydata - i) > 0.47):
            heat_hover.hide()
            return
        code, borough = codes[i], BOROUGHS[j]
        value = float(state["grid"][i, j])
        measure = state["measure"]
        numerator = 0
        denominator = 0
        if (borough, code) in state["borough_code_metrics"].index:
            numerator = int(state["borough_code_metrics"].loc[
                (borough, code), measure.lower()
            ])
        if borough in state["borough_totals"].index:
            denominator = int(state["borough_totals"].loc[borough, measure.lower()])
        unit = ("restaurants with recorded violations"
                if measure == "Restaurants" else "recorded citations")
        if denominator == 0:
            note = f"{borough}  ·  N/A: no matching records"
        else:
            note = (
                f"{borough}  ·  {value:.1f}% of {unit}  ·  "
                f"{numerator:,} / {denominator:,}"
            )
        heat_hover.show(
            ("heat", code, borough), code_heading(code),
            full_description(code), note
        )

    bar_canvas.mpl_connect("motion_notify_event", on_bar_hover)
    heat_canvas.mpl_connect("motion_notify_event", on_heat_hover)
    bar_canvas.mpl_connect("figure_leave_event", bar_hover.hide)
    heat_canvas.mpl_connect("figure_leave_event", heat_hover.hide)
    bar_canvas.get_tk_widget().bind("<Leave>", bar_hover.hide, add="+")
    heat_canvas.get_tk_widget().bind("<Leave>", heat_hover.hide, add="+")
    token = object()  # marks changes made by this tab

    def publish_filters(_evt=None):
        """Borough and cuisine are shared with the other tabs."""
        borough = selections["Borough"].get()
        cuisine = selections["Cuisine"].get()
        shared_filters.filters.set(
            borough=None if borough == "All boroughs" else borough,
            cuisine=None if cuisine == "All cuisines" else cuisine,
            source=token,
        )
        refresh()

    def apply_shared_filters():
        """Another tab changed the borough or cuisine: follow it."""
        selections["Borough"].set(shared_filters.filters.borough or "All boroughs")
        selections["Cuisine"].set(shared_filters.filters.cuisine or "All cuisines")
        refresh()

    for widget in (year_cb, severity_cb, metric_cb):
        widget.bind("<<ComboboxSelected>>", lambda _evt: refresh())
    for widget in (borough_cb, cuisine_cb):
        widget.bind("<<ComboboxSelected>>", publish_filters)
    shared_filters.link(frame, apply_shared_filters, token)

    # Start from whatever the other tabs have selected
    selections["Borough"].set(shared_filters.filters.borough or "All boroughs")
    selections["Cuisine"].set(shared_filters.filters.cuisine or "All cuisines")
    refresh()
    frame.chart_interactions = {
        "bar_hover": bar_hover, "heat_hover": heat_hover,
        "bar_canvas": bar_canvas, "heat_canvas": heat_canvas,
        "state": state,
    }
    return frame


if __name__ == "__main__":
    import tkinter as tk

    root = tk.Tk()
    root.title("NYC Food Safety | Violation Distribution")
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    root.geometry(f"{min(1400, max(1100, screen_width - 50))}x"
                  f"{min(840, max(670, screen_height - 110))}")
    root.minsize(1100, 670)
    try:
        build_panel(root).pack(fill="both", expand=True)
    except (FileNotFoundError, ValueError) as e:
        import tkinter.messagebox as messagebox
        messagebox.showerror("Cannot load inspection data", str(e))
        raise
    root.mainloop()