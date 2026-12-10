"""Tkinter map of NYC street segments colored by count or average score.

Scroll over the plot to zoom in or out. Drag with the left mouse button to pan.
The panel accepts the shared inspection DataFrame used by ``main.py``.
"""

from pathlib import Path
from tkinter import ttk
import tkinter as tk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

HEATMAP_CACHE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "nyc_street_heatmap_20261116.npz"
)
STREET_COUNT_BINS = (
    (1, 1, "1", "#fee08b"),
    (2, 3, "2–3", "#fdae61"),
    (4, 7, "4–7", "#f46d43"),
    (8, float("inf"), "8+", "#a50026"),
)
AVERAGE_SCORE_BINS = (
    (float("-inf"), 13, "≤13", "#63A91F"),
    (13, 27, "14–27", "#F7D85C"),
    (27, 50, "28–50", "#D95F0E"),
    (50, float("inf"), ">50", "#7A0000"),
)


class HeatmapPanel(ttk.Frame):
    """Preprocessed NYC street metrics with zooming and panning."""

    def __init__(self, parent, _inspection_df=None):
        super().__init__(parent, padding=(12, 10))
        self.drag_start = None
        self.dragging = False
        self.render_job = None
        self.metric = tk.StringVar(value="count")

        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=(0, 5))
        ttk.Label(
            controls,
            text="Color streets by:",
        ).pack(side="left", padx=(0, 6))
        ttk.Radiobutton(
            controls,
            text="Restaurant count",
            variable=self.metric,
            value="count",
            command=self._select_metric,
        ).pack(side="left")
        ttk.Radiobutton(
            controls,
            text="Average inspection score",
            variable=self.metric,
            value="score",
            command=self._select_metric,
        ).pack(side="left", padx=(6, 12))
        self.status = tk.StringVar(value="Loading heatmap cache…")
        ttk.Label(
            controls,
            textvariable=self.status,
            foreground="#586674",
        ).pack(side="right")
        self.update_idletasks()

        try:
            with np.load(HEATMAP_CACHE, allow_pickle=False) as cache:
                self.map_bounds = tuple(cache["map_bounds"].tolist())
                self.cached_paths = {
                    key: self._read_cached_paths(cache, key)
                    for key in (
                        "boundary",
                        "count_base", "count_0", "count_1", "count_2", "count_3",
                        "score_base", "score_0", "score_1", "score_2", "score_3",
                    )
                }
        except (OSError, KeyError, ValueError) as error:
            self.status.set("Heatmap cache is missing or invalid")
            ttk.Label(
                self,
                text=(
                    "The prebuilt street heatmap cache is unavailable.\n"
                    "Run `python -m visualizations.buildheatmapcache` after "
                    f"updating inspection data.\n\n{error}"
                ),
                justify="center",
                wraplength=800,
            ).pack(fill="both", expand=True)
            return
        self.status.set("⌘↑ / ⌘↓ to zoom · drag to pan")

        self.figure = Figure(figsize=(9, 6), dpi=72)
        self.figure.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_drag)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        widget = self.canvas.get_tk_widget()
        self.bind_all("<Command-Up>", self._zoom_in_key, add="+")
        self.bind_all("<Command-Down>", self._zoom_out_key, add="+")
        widget.bind("<ButtonRelease-1>", self._on_release, add="+")
        self._draw_static_map()

    @staticmethod
    def _read_cached_paths(cache, key):
        coordinates = cache[f"{key}_coordinates"]
        offsets = cache[f"{key}_offsets"]
        return [coordinates[start:end] for start, end in zip(offsets[:-1], offsets[1:])]

    def _draw_static_map(self):
        """Create all map artists once; interactions only change axis limits."""
        west, south, east, north = self.map_bounds
        self.ax.margins(0)
        self.ax.set_xlim(west, east)
        self.ax.set_ylim(south, north)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_axis_off()

        self.layers = {"count": [], "score": []}
        self.base_layers = {"count": None, "score": None}
        for metric, bins in (
            ("count", STREET_COUNT_BINS),
            ("score", AVERAGE_SCORE_BINS),
        ):
            base_paths = self.cached_paths[f"{metric}_base"]
            if base_paths:
                base = LineCollection(
                    base_paths, colors="#b9c1c8",
                    linewidths=0.45, zorder=1, rasterized=True,
                )
                self.ax.add_collection(base)
                self.base_layers[metric] = base
                self.layers[metric].append(base)
            for bin_index, (_low, _high, _label, color) in enumerate(bins):
                lines = self.cached_paths[f"{metric}_{bin_index}"]
                if not lines:
                    continue
                collection = LineCollection(
                    lines, colors=color,
                    linewidths=1.2, zorder=3, rasterized=True,
                )
                self.ax.add_collection(collection)
                self.layers[metric].append(collection)

        count_handles = [Line2D([0], [0], color="#b9c1c8", lw=1.5, label="0")]
        count_handles.extend(
            Line2D([0], [0], color=color, lw=2, label=label)
            for _low, _high, label, color in STREET_COUNT_BINS
        )
        score_handles = [Line2D([0], [0], color="#b9c1c8", lw=1.5, label="No score")]
        score_handles.extend(
            Line2D([0], [0], color=color, lw=2, label=label)
            for _low, _high, label, color in AVERAGE_SCORE_BINS
        )

        self.boundary_layer = LineCollection(
            self.cached_paths["boundary"],
            colors="#394c58",
            linewidths=0.8,
            zorder=4,
        )
        self.ax.add_collection(self.boundary_layer)
        self.count_legend = self.ax.legend(
            handles=count_handles,
            title="Restaurants per street segment",
            loc="lower left",
            framealpha=0.92,
        )
        self.ax.add_artist(self.count_legend)
        self.score_legend = self.ax.legend(
            handles=score_handles,
            title="Average inspection score",
            loc="lower left",
            framealpha=0.92,
        )
        self._select_metric(render=False)
        self.ax.set_xlim(west, east)
        self.ax.set_ylim(south, north)
        self.ax.set_aspect("equal", adjustable="box")
        self._request_render()

    def _select_metric(self, render=True):
        """Switch prebuilt layers and legends without recomputing geometry."""
        metric = self.metric.get()
        for name, artists in self.layers.items():
            visible = name == metric
            for artist in artists:
                artist.set_visible(visible)
        self.count_legend.set_visible(metric == "count")
        self.score_legend.set_visible(metric == "score")
        if render:
            self._request_render()

    def _constrain_view(self, xlim, ylim):
        """Keep the viewport inside NYC and no larger than the city bounds."""
        west, south, east, north = self.map_bounds
        width = min(xlim[1] - xlim[0], east - west)
        height = min(ylim[1] - ylim[0], north - south)
        center_x = (xlim[0] + xlim[1]) / 2
        center_y = (ylim[0] + ylim[1]) / 2
        left = min(max(center_x - width / 2, west), east - width)
        bottom = min(max(center_y - height / 2, south), north - height)
        return (left, left + width), (bottom, bottom + height)

    def _zoom_in_key(self, _event):
        self._zoom_at(*self._view_center(), 1)
        return "break"

    def _zoom_out_key(self, _event):
        self._zoom_at(*self._view_center(), -1)
        return "break"

    def _on_scroll(self, event):
        """Zoom with the mouse wheel around the pointer location."""
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        step = float(event.step or 0)
        if step:
            self._zoom_at(event.xdata, event.ydata, step)

    def _view_center(self):
        left, right = self.ax.get_xlim()
        bottom, top = self.ax.get_ylim()
        return (left + right) / 2, (bottom + top) / 2

    def _zoom_at(self, x, y, step):
        if step == 0:
            return
        factor = np.exp(-0.18 * step)
        left, right = self.ax.get_xlim()
        bottom, top = self.ax.get_ylim()
        width, height = right - left, top - bottom
        x_ratio = (x - left) / width
        y_ratio = (y - bottom) / height
        new_width, new_height = width * factor, height * factor
        new_xlim = (
            x - x_ratio * new_width,
            x + (1 - x_ratio) * new_width,
        )
        new_ylim = (
            y - y_ratio * new_height,
            y + (1 - y_ratio) * new_height,
        )
        new_xlim, new_ylim = self._constrain_view(new_xlim, new_ylim)
        self.ax.set_xlim(new_xlim)
        self.ax.set_ylim(new_ylim)
        self._request_render()

    def _request_render(self):
        """Coalesce rapid input into at most one redraw every 35 ms."""
        if self.render_job is None:
            self.render_job = self.after(35, self._render_pending)

    def _render_pending(self):
        self.render_job = None
        self.canvas.draw_idle()

    def _on_press(self, event):
        if event.inaxes is self.ax and event.button == 1:
            self.dragging = False
            self.drag_start = (
                event.x,
                event.y,
                self.ax.get_xlim(),
                self.ax.get_ylim(),
            )

    def _on_drag(self, event):
        if self.drag_start is None:
            return
        start_x, start_y, xlim, ylim = self.drag_start
        if not self.dragging:
            if (event.x - start_x) ** 2 + (event.y - start_y) ** 2 < 9:
                return
            self.dragging = True
            base_layer = self.base_layers[self.metric.get()]
            if base_layer is not None:
                base_layer.set_visible(False)
            self.boundary_layer.set_visible(False)
        bbox = self.ax.bbox
        dx = (event.x - start_x) * (xlim[1] - xlim[0]) / bbox.width
        dy = (event.y - start_y) * (ylim[1] - ylim[0]) / bbox.height
        new_xlim = (xlim[0] - dx, xlim[1] - dx)
        new_ylim = (ylim[0] - dy, ylim[1] - dy)
        new_xlim, new_ylim = self._constrain_view(new_xlim, new_ylim)
        self.ax.set_xlim(new_xlim)
        self.ax.set_ylim(new_ylim)
        self._request_render()

    def _on_release(self, _event):
        if self.dragging:
            base_layer = self.base_layers[self.metric.get()]
            if base_layer is not None:
                base_layer.set_visible(True)
            self.boundary_layer.set_visible(True)
            self._request_render()
        self.dragging = False
        self.drag_start = None


def build_panel(parent, inspection_df=None):
    """Build the panel from its preprocessed cache; source data is unused here."""
    return HeatmapPanel(parent, inspection_df)


def main():
    root = tk.Tk()
    root.title("NYC Restaurant Inspection Heatmap")
    root.geometry("1100x780")
    build_panel(root).pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()
