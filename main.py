"""Launch the shared, five-tab NYC restaurant visualization application."""

import tkinter as tk
from tkinter import messagebox, ttk

from data.inspection_data import load_inspection_data
from visualizations import (
    cuisine_distribution,
    heatmap,
    scores_by_borough,
    violation_distribution,
    restaurant_map,
)


APP_TITLE = "NYC Restaurant Inspections"


class VisualizationApp:
    """One window that loads inspection history once and shares it with tabs."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.failed = False
        root.title(APP_TITLE)
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        root.geometry(f"{min(1400, max(1100, screen_width - 50))}x"
                      f"{min(840, max(670, screen_height - 110))}")
        root.minsize(1000, 650)

        self.status = ttk.Label(root, text="Loading inspection history…", anchor="w")
        self.status.pack(fill="x", padx=12, pady=(8, 0))
        root.update_idletasks()

        try:
            # One source read; each visualization derives its own view from
            # the shared raw frame, preserving its own filtering rules.
            self.inspection_data = load_inspection_data()
            self.violation_data = violation_distribution.prepare_data(
                self.inspection_data
            )
            self.cuisine_data = cuisine_distribution.prepare_data(
                self.inspection_data
            )
        except (FileNotFoundError, ValueError, KeyError) as error:
            self.failed = True
            self.status.destroy()
            messagebox.showerror("Cannot load inspection data", str(error), parent=root)
            root.destroy()
            return

        self.status.destroy()
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)

        self._add_panel(
            "Cuisine distribution",
            lambda parent: cuisine_distribution.build_panel(
                parent, self.cuisine_data
            ),
        )
        self._add_panel(
            "Violation distribution",
            lambda parent: violation_distribution.build_panel(parent, self.violation_data),
        )
        self._add_panel(
            "Average inspection scores by borough",
            lambda parent: scores_by_borough.build_panel(parent, self.inspection_data),
        )
        self._add_panel(
            "Restaurant map",
            lambda parent: restaurant_map.build_panel(parent, self.inspection_data),
        )
        self._add_panel(
            "Restaurant/inspection heatmap",
            lambda parent: heatmap.build_panel(parent, self.inspection_data),
        )

    def _add_panel(self, title, build_panel):
        tab = ttk.Frame(self.notebook)
        # Keeping the shared source on each tab gives future panels the same
        # simple integration point as the two implemented visualizations.
        tab.inspection_data = self.inspection_data
        self.notebook.add(tab, text=title)
        build_panel(tab).pack(fill="both", expand=True)

    def _add_placeholder(self, title):
        tab = ttk.Frame(self.notebook, padding=24)
        tab.inspection_data = self.inspection_data
        ttk.Label(
            tab,
            text=f"{title} visualization will appear here.",
            anchor="center",
            justify="center",
        ).pack(fill="both", expand=True)
        self.notebook.add(tab, text=title)


def main():
    root = tk.Tk()
    app = VisualizationApp(root)
    if not app.failed:
        root.mainloop()


if __name__ == "__main__":
    main()
