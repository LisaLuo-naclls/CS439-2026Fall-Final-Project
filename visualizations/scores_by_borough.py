""" 
NYC borough average inspection scores visualization.

Displays the average inspection scores by borough over time via a color map of NYC and a line chart of all its boroughs.
Run by running the main.py file.

"""

import io
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import geopandas as gpd
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import pandas as pd
from shapely.geometry import Point

try:
    from visualizations import shared_filters
except ImportError:  # running this file directly from the visualizations folder
    import shared_filters

BORO_MAP = {
    "1": "Manhattan",
    "2": "Bronx",
    "3": "Brooklyn",
    "4": "Queens",
    "5": "Staten Island",
}

LINE_COLORS = {
    "Manhattan": "#1f77b4",
    "Bronx": "#ff7f0e",
    "Brooklyn": "#2ca02c",
    "Queens": "#d62728",
    "Staten Island": "#9467bd",
}

# getting the data from all_inspections.csv
def load_data():
    """loads all_inspections.csv"""
    csv = Path(__file__).resolve().parent.parent / "data" / "all_inspections.csv"
    path = Path(csv)
    if path.is_file():
        return pd.read_csv(path, dtype={"CAMIS": "string"}, low_memory=False)

    part1 = path.with_name(path.name + ".part1")
    part2 = path.with_name(path.name + ".part2")
    raw_bytes = io.BytesIO(part1.read_bytes() + part2.read_bytes())
    return pd.read_csv(raw_bytes, dtype={"CAMIS": "string"}, low_memory=False)


def prepare_data(raw_df):
    """builds a monthly table of scores"""
    df = raw_df.copy()
    df["BORO"] = df["BORO"].astype(str).str.strip().str.title()
    df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
    df["SCORE"] = pd.to_numeric(df["SCORE"], errors="coerce")
    df["SCORE"] = df["SCORE"].where(df["SCORE"] >= 0)

    # adding the cuisine filter to the viz
    if "CUISINE DESCRIPTION" in df:
        df["CUISINE DESCRIPTION"] = (
            df["CUISINE DESCRIPTION"].astype("string").str.strip()
        )

    # only keeping inspection dates after 1/1/2021
    valid = df["BORO"].isin(BORO_MAP.values()) & (df["INSPECTION DATE"] >= "2021-01-01")
    df = df.loc[valid].copy()
    if df.empty:
        raise ValueError("No valid restaurant inspections available to plot.")

    df["month_year"] = df["INSPECTION DATE"].dt.to_period("M").astype(str)

    # getting all months
    start_month = pd.Period(f"{df['INSPECTION DATE'].min().year}-01", freq="M")
    all_months = pd.period_range(
        start_month,
        df["INSPECTION DATE"].max().to_period("M"),
        freq="M",
    ).astype(str)

    avg_table = df.pivot_table(
        index="month_year", columns="BORO", values="SCORE", aggfunc="mean"
    )
    avg_table = avg_table.reindex(index=all_months, columns=BORO_MAP.values())
    if avg_table.dropna(how="all").empty:
        raise ValueError("No scored restaurant inspections available to plot.")

    return df, avg_table


class BoroughScorePanel(ttk.Frame):
    """Interactive borough score map and timeseries line chart"""

    def __init__(self, parent, df=None):
        super().__init__(parent, padding=(10, 8))
        self._token = object()  # marks changes made by this tab
        self.selected_boro = shared_filters.filters.borough

        # loading the data
        raw_df = load_data() if df is None else df
        self.full_df, self.avg_table = prepare_data(raw_df)
        self.df = self.full_df
        self.months = list(self.avg_table.index)
        self.monthly_groups = {
            key: group for key, group in self.df.groupby(["BORO", "month_year"])
        }

        # creating the cuisine filter
        self._build_cuisine_filter()

        self.month_idx = 0
        self.hovered_boro = None

        # color map
        self.cmap = cm.viridis
        vmin = float(self.avg_table.min().min())
        vmax = float(self.avg_table.max().max())
        self.norm = mcolors.Normalize(vmin=vmin, vmax=max(vmax, vmin + 1.0))


        # setting up the canvas and titles
        self.figure = Figure(figsize=(13.5, 6.8))
        self.figure.suptitle(
            "Average NYC Restaurant Inspection Scores by Borough",
            fontsize=15, fontweight="bold", y=0.97,
        )
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.ax_map = self.figure.add_axes([0.16, 0.10, 0.36, 0.78])
        self.ax_line = self.figure.add_axes([0.58, 0.27, 0.39, 0.59])
        self.ax_map.axis("off")

        self._draw_map()
        self._draw_line_chart()
        self._draw_sidebar()
        self._build_slider()

        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.canvas.mpl_connect("figure_leave_event", self._on_hover)
        self.canvas.mpl_connect("button_press_event", self._on_click)

        self._set_month(0)

        # Borough and cuisine are shared with the other tabs
        shared_filters.link(self, self._apply_shared, self._token)
        self._apply_shared()

    # draws the map from the geojson file for the boroughs
    def _draw_map(self):
        geo = Path(__file__).resolve().parent.parent / "data" / "Borough_Boundaries_20261116.geojson"
        map_df = gpd.read_file(geo)
        if map_df.crs is not None:
            map_df = map_df.to_crs("EPSG:4326")

        map_df["borough"] = map_df["borocode"].astype(str).str.strip().map(BORO_MAP)
        map_df = map_df.dropna(subset=["borough"])

        self.collections = {}
        self.geometries = {}
        self.labels = {}

        for idx, row in map_df.iterrows():
            boro = row["borough"]
            geom = row["geometry"]
            map_df.iloc[[idx]].plot(
                ax=self.ax_map, color="white", edgecolor="black", linewidth=0.8
            )
            self.collections[boro] = self.ax_map.collections[-1]
            self.geometries[boro] = geom

            main_shape = (
                max(geom.geoms, key=lambda g: g.area)
                if geom.geom_type == "MultiPolygon"
                else geom
            )
            pt = main_shape.representative_point()
            self.labels[boro] = self.ax_map.text(
                pt.x, pt.y, boro,
                ha="center", va="center", fontsize=8, fontweight="bold", zorder=5,
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.75,
                ),
            )

    # draws the line chart for each borough
    def _draw_line_chart(self):
        x_vals = range(len(self.months))
        self.lines = {}
        for boro, color in LINE_COLORS.items():
            (line,) = self.ax_line.plot(
                x_vals, self.avg_table[boro],
                label=boro, color=color, linewidth=1.0, alpha=0.8, zorder=2,
            )
            self.lines[boro] = line

        self.vline = self.ax_line.axvline(
            0, color="#333333", linestyle="--", linewidth=1.1, zorder=4
        )
        (self.hover_dot,) = self.ax_line.plot(
            [], [], marker="o", markersize=5.5, linestyle="none", zorder=6
        )

        # title for line chart
        self.ax_line.set_title(
            "Average Inspection Score by Borough Over Time", fontsize=12, pad=10
        )
        self.ax_line.set_ylabel("Average Score")
        self.ax_line.set_xlabel("Month")

        # ticks every 6 mos
        ticks = list(range(0, len(self.months), 6))
        self.ax_line.set_xticks(ticks)
        self.ax_line.set_xticklabels(
            [self.months[i] for i in ticks], rotation=45, ha="right", fontsize=8
        )
        self.ax_line.grid(True, linestyle=":", alpha=0.5)
        self.ax_line.legend(loc="upper right", fontsize=8.5)

    # draw the infobox showing the tooltip info
    def _draw_sidebar(self):
        self.info_box = self.figure.text(
            0.015, 0.90, "", fontsize=9.5, va="top", ha="left", visible=False,
            bbox=dict(
                facecolor="white", edgecolor="#333333", boxstyle="round,pad=0.5", lw=0.8
            ),
        )

        cbar_ax = self.figure.add_axes([0.045, 0.22, 0.018, 0.34])
        self.mappable = cm.ScalarMappable(cmap=self.cmap, norm=self.norm)
        self.cbar = self.figure.colorbar(self.mappable, cax=cbar_ax)
        self.cbar.ax.set_title("Average Score", fontsize=9, color="#444444", pad=8)
        self.cbar.outline.set_visible(False)

        # little help box with text
        self.figure.legend(
            handles=[mpatches.Patch(color="black", label="no data")],
            loc="lower left", bbox_to_anchor=(0.03, 0.12), frameon=False, fontsize=9,
        )
        self.figure.text(
            0.97, 0.02,
            "Hover over a borough for details; click it to keep it selected.\n"
            "Drag the slider at the bottom to select the month.\n"
            "Lower scores indicate a more safety-compliant restaurant.",
            fontsize=8.5, color="#333333", ha="right", va="bottom",
            multialignment="left",
            bbox=dict(
                facecolor="#f8f9fa", edgecolor="#cccccc", boxstyle="round,pad=0.45", lw=0.8
            ),
        )

    # slider for the years
    def _build_slider(self):
        bar = ttk.Frame(self, padding=(16, 4, 16, 2))
        bar.pack(fill="x")

        ttk.Label(bar, text=self.months[0]).pack(side="left", padx=(0, 8))
        self.month_label = tk.StringVar(value=f"Selected Month: {self.months[0]}")

        slider = ttk.Scale(
            bar, from_=0, to=max(0, len(self.months) - 1),
            orient="horizontal", command=self._on_slider_move,
        )
        slider.pack(side="left", fill="x", expand=True)
        if len(self.months) <= 1:
            slider.state(["disabled"])

        ttk.Label(bar, text=self.months[-1]).pack(side="left", padx=(8, 16))
        ttk.Label(
            bar, textvariable=self.month_label,
            font=("TkDefaultFont", 10, "bold"), width=22, anchor="e",
        ).pack(side="left")

    # collecting all the details for hte specific borough at the current month/year
    def _format_details(self, boro, month):
        group = self.monthly_groups.get((boro, month))
        if group is None or group["SCORE"].dropna().empty:
            return f"{boro} ({month})\nNo inspection data"

        scores = group["SCORE"].dropna()
        lines = [
            f"{boro} ({month})",
            f"Average Score: {scores.mean():.2f}",
            f"Median Score: {scores.median():.1f}",
            f"Score Range: {scores.min():.0f} - {scores.max():.0f}",
            f"Number of Violations: {len(group):,}",
        ]
        if "CAMIS" in group:
            lines.append(f"Restaurants: {group['CAMIS'].nunique():,}")
        if "CRITICAL FLAG" in group:
            critical_count = (group["CRITICAL FLAG"] == "Critical").sum()
            lines.append(f"Critical Flags: {critical_count:,}")
        if "GRADE" in group:
            counts = group["GRADE"].value_counts()
            grades = [f"{g}: {counts[g]}" for g in ("A", "B", "C") if g in counts]
            if grades:
                lines.append("Grades: " + " | ".join(grades))
        return "\n".join(lines)

    def _set_month(self, idx):
        self.month_idx = idx
        month = self.months[idx]
        self.month_label.set(f"Selected Month: {month}")
        self.vline.set_xdata([idx, idx])

        for boro, collection in self.collections.items():
            score = self.avg_table.at[month, boro]
            if pd.isna(score):
                collection.set_facecolor("black")
                self.labels[boro].set_text(boro)
            else:
                collection.set_facecolor(self.cmap(self.norm(score)))
                self.labels[boro].set_text(f"{boro}\n{score:.2f}")

        target = self.hovered_boro or self.selected_boro
        if target is not None:
            self._highlight_borough(target)

        self.canvas.draw_idle()

    def _highlight_borough(self, target):
        month = self.months[self.month_idx]

        for boro, line in self.lines.items():
            is_selected = boro == target
            if target is None:
                line.set(linewidth=1.0, alpha=0.8, zorder=2)
            elif is_selected:
                line.set(linewidth=2.2, alpha=1.0, zorder=5)
            else:
                line.set(linewidth=0.7, alpha=0.18, zorder=1)

            self.collections[boro].set(
                linewidth=2.2 if is_selected else 0.8,
                edgecolor="#FFD700" if is_selected else "black",
                zorder=3 if is_selected else 1,
            )

        if target is None:
            self.info_box.set_visible(False)
            self.hover_dot.set_data([], [])
            return

        self.info_box.set_text(self._format_details(target, month))
        self.info_box.set_visible(True)

        score = self.avg_table.at[month, target]
        if pd.notna(score):
            self.hover_dot.set_data([self.month_idx], [score])
            self.hover_dot.set_color(LINE_COLORS[target])
        else:
            self.hover_dot.set_data([], [])

    def _on_slider_move(self, value):
        idx = int(round(float(value)))
        if idx != self.month_idx:
            self._set_month(idx)

    def _on_hover(self, event):
        hovered = None
        if event.inaxes == self.ax_map and event.xdata is not None:
            point = Point(event.xdata, event.ydata)
            for boro, geom in self.geometries.items():
                if geom.contains(point):
                    hovered = boro
                    break

        if hovered != self.hovered_boro:
            self.hovered_boro = hovered
            self._highlight_borough(hovered or self.selected_boro)
            self.canvas.draw_idle()

    def _borough_at(self, event):
        """Name of the borough under the mouse on the map, or None."""
        if event.inaxes != self.ax_map or event.xdata is None:
            return None
        point = Point(event.xdata, event.ydata)
        for boro, geom in self.geometries.items():
            if geom.contains(point):
                return boro
        return None

    def _on_click(self, event):
        """Click a borough to keep it selected (shared with the other tabs);
        click it again, or the water, to clear."""
        if event.inaxes != self.ax_map:
            return
        clicked = self._borough_at(event)
        self._select_borough(None if clicked in (None, self.selected_boro) else clicked,
                             publish=True)

    def _select_borough(self, name, publish=False):
        self.selected_boro = name
        if publish:
            shared_filters.filters.set(borough=name, source=self._token)
        self._highlight_borough(self.hovered_boro or self.selected_boro)
        self.canvas.draw_idle()

    def _apply_shared(self):
        """Another tab changed the borough or cuisine: follow it."""
        cuisine = shared_filters.filters.cuisine or "All cuisines"
        if self.cuisine_var.get() != cuisine:
            self.cuisine_var.set(cuisine)
            self._apply_cuisine()
        self._select_borough(shared_filters.filters.borough)

    # filter for the cuisine selectioin
    def _build_cuisine_filter(self):
        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=(0, 4))

        cuisines = []
        if "CUISINE DESCRIPTION" in self.full_df:
            scored = self.full_df.dropna(subset=["SCORE"])
            cuisines = sorted(
                (c for c in scored["CUISINE DESCRIPTION"].dropna().unique() if c),
                key=str.casefold,
            )

        ttk.Label(controls, text="Cuisine:").pack(side="left", padx=(4, 6))
        self.cuisine_var = tk.StringVar(value="All cuisines")
        dropdown = ttk.Combobox(
            controls,
            textvariable=self.cuisine_var,
            values=["All cuisines"] + cuisines,
            state="readonly",
            width=28,
        )
        dropdown.pack(side="left")
        dropdown.bind("<<ComboboxSelected>>", self._on_cuisine_change)

    # helper function to refresh the map
    def _on_cuisine_change(self, event=None):
        selected = self.cuisine_var.get()
        shared_filters.filters.set(
            cuisine=None if selected == "All cuisines" else selected,
            source=self._token,
        )
        self._apply_cuisine()

    def _apply_cuisine(self):
        selected = self.cuisine_var.get()
        if selected == "All cuisines":
            self.df = self.full_df
        else:
            self.df = self.full_df[self.full_df["CUISINE DESCRIPTION"] == selected]

        # recalc the monthly averages
        self.avg_table = (
            self.df.pivot_table(
                index="month_year", columns="BORO", values="SCORE", aggfunc="mean"
            )
            .reindex(index=self.months, columns=BORO_MAP.values())
        )
        self.monthly_groups = {
            key: group for key, group in self.df.groupby(["BORO", "month_year"])
        }

        # render the color bar again
        valid_scores = self.avg_table.stack()
        if not valid_scores.empty:
            vmin = float(valid_scores.min())
            vmax = float(valid_scores.max())
            self.norm = mcolors.Normalize(vmin=vmin, vmax=max(vmax, vmin + 1.0))
            self.mappable.set_norm(self.norm)
            self.cbar.update_normal(self.mappable)

        # update line chart
        for boro, line in self.lines.items():
            line.set_ydata(self.avg_table[boro])
        self.ax_line.relim()
        self.ax_line.autoscale_view(scalex=False, scaley=True)

        # reset the month
        self._set_month(self.month_idx)


def build_panel(parent, df=None):
    """create the borough scores panel for main.py."""
    return BoroughScorePanel(parent, df)


def main():
    root = tk.Tk()
    root.title("NYC Average Inspection Scores by Borough")
    root.geometry("1280x760")
    build_panel(root).pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()