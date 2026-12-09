"""
Intro page: how to use the app and how to read the scores and codes.

Place this file in the visualizations/ folder of the repo.

Add it as the FIRST tab in main.py (two lines):
    from visualizations import intro                      # with the other imports
    self._add_panel("Start here",                         # before the other _add_panel calls
                    lambda parent: intro.build_panel(parent, self.inspection_data))

The four "steps" are clickable and jump to the matching tab. A tab is found by
a keyword in its title (see STEPS below), so renaming a tab only matters if the
keyword disappears from the new name.

Run on its own:   python intro.py
"""

import tkinter as tk
from tkinter import ttk

import matplotlib
from matplotlib import font_manager
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.textpath import TextToPath

# ----------------------------------------------------------------------
# Content (edit the words here)
# ----------------------------------------------------------------------
TITLE = "NYC Restaurant Inspections"
SUBTITLE = "Find where to eat, and how clean it is, in four steps."

# keys: words looked for (in order) in the tab titles to find the tab to open
STEPS = [
    dict(title="Pick your dealbreaker",
         body="Choose a violation you can't stand, like mice, and see which "
              "boroughs have the most.",
         tab="Violation distribution", keys=("violation",)),
    dict(title="Find your food",
         body="Choose a borough, then click a cuisine to see where it is "
              "most common.",
         tab="Cuisine distribution", keys=("cuisine",)),
    dict(title="Zoom in on the map",
         body="Filter to your cuisine and find the streets and restaurants "
              "with the best scores.",
         tab="Restaurant map", keys=("restaurant map", "heatmap", "map")),
    dict(title="Check the trend",
         body="Optional: see whether that area has been getting cleaner or "
              "worse over time.",
         tab="Scores over time", keys=("score",)),
]

SCORE_TEXT = ("Every violation adds penalty points, so a lower score means "
              "a cleaner restaurant.")
# (label inside chip, grade shown under it, chip color, chip text color)
SCORE_CHIPS = [
    ("\u226413", "A", "#1a9850", "white"),
    ("14\u201327", "B", "#fee08b", "#2B2622"),
    ("28\u201350", "C", "#f46d43", "white"),
    ("50+", "C", "#a50026", "white"),
]
SCORE_NOTE = "Grades N, Z and P mean not graded yet."

CRITICAL_COLOR = "#CC6B4E"      # same colors as the violation tab
NONCRITICAL_COLOR = "#4385A5"
FLAGS = [
    ("Critical", CRITICAL_COLOR, "most likely to make people sick"),
    ("Not critical", NONCRITICAL_COLOR, "general upkeep"),
]
# (code, short description, is_critical)
CODES = [
    ("04L", "Evidence of mice", True),
    ("02G", "Cold food kept too warm", True),
    ("08A", "Conditions that attract pests", False),
    ("10F", "Unclean non-food surfaces", False),
]

NOTES = [
    "Only restaurants open when the data was posted (Nov 2026) are included.",
    "Each restaurant counts once, by its latest inspection up to the year you pick.",
    "Records are sparse before 2022, so earlier years look thin.",
    "Source: NYC Department of Health inspection results.",
]

# ----------------------------------------------------------------------
# Look (same palette as the cuisine tab)
# ----------------------------------------------------------------------
_CMAP = matplotlib.colormaps["YlOrRd"]
BG = "#FFFFFF"
CARD = "#FAF6F2"
CARD_HOVER = "#F5EBE1"
INK = "#2B2622"
INK_SOFT = "#6F665F"
INK_FAINT = "#A39A93"
ACCENT = to_hex(_CMAP(0.60))        # same orange as the bars in the cuisine tab
ACCENT_DARK = "#D9531E"              # number badges and "open tab" links (burnt orange)


def _pick_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Arial", "DejaVu Sans"):
        if name in available:
            return name
    return "DejaVu Sans"


FONT = _pick_font()

# The page is designed on a 1100 x 700 canvas and scaled to fit the window.
W, H = 1100, 690
MARGIN = 40


# ----------------------------------------------------------------------
# Text measuring and wrapping (so every line fits its card)
# ----------------------------------------------------------------------
_TEXT_TO_PATH = TextToPath()


def text_width(text, size, bold=False):
    """Width in design pixels of `text` at font size `size` (design pixels)."""
    prop = FontProperties(family=FONT, size=size * 0.72,
                          weight="bold" if bold else "normal")
    width_points, _, _ = _TEXT_TO_PATH.get_text_width_height_descent(text, prop, False)
    return width_points / 0.72


def wrap(text, size, max_width, bold=False):
    """Split text into lines no wider than max_width."""
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if current and text_width(trial, size, bold) > max_width:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def render(fig, hover=None):
    """
    Draw the whole page onto `fig` (replacing what was there), scaled to the
    figure size. Returns [(x0, y0, x1, y1, step_index), ...] for the clickable
    step cards, in design coordinates.
    """
    fig.clear()
    fig.set_facecolor(BG)
    width_px, height_px = fig.get_size_inches() * fig.dpi
    scale = max(min(width_px / W, height_px / H), 0.4)
    pad_x = (width_px / scale - W) / 2
    pad_y = (height_px / scale - H) / 2

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(-pad_x, W + pad_x)
    ax.set_ylim(H + pad_y, -pad_y)  # y grows downward, like a page

    def points(size):  # design pixels -> font points at the current scale
        return size * scale * 72 / fig.dpi

    def text(x, y, string, size, color=INK, bold=False, ha="left", va="top"):
        return ax.text(x, y, string, fontsize=points(size), color=color,
                       fontweight="bold" if bold else "normal", ha=ha, va=va,
                       fontfamily=FONT)

    def card(x, y, w, h, color=CARD, radius=14):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=0, facecolor=color))

    # ---------- header ----------
    text(MARGIN, 30, TITLE, 32, bold=True)
    text(MARGIN, 80, SUBTITLE, 16, INK_SOFT)

    # ---------- the four steps ----------
    text(MARGIN, 134, "A GOOD WAY TO EXPLORE", 11.5, INK_FAINT, bold=True)
    text(W - MARGIN, 134, "Click a step to open its tab", 11.5, INK_FAINT, ha="right")

    gap = 30
    card_w = (W - 2 * MARGIN - 3 * gap) / 4
    step_y, step_h = 160, 186
    rects = []
    for i, step in enumerate(STEPS):
        x = MARGIN + i * (card_w + gap)
        card(x, step_y, card_w, step_h, CARD_HOVER if hover == i else CARD)
        rects.append((x, step_y, x + card_w, step_y + step_h, i))

        ax.add_patch(Circle((x + 32, step_y + 34), 16, color=ACCENT_DARK, lw=0))
        text(x + 32, step_y + 34, str(i + 1), 16, "white", bold=True,
             ha="center", va="center")

        inner = card_w - 36
        y = step_y + 64
        for line in wrap(step["title"], 15.5, inner, bold=True):
            text(x + 18, y, line, 15.5, bold=True)
            y += 22
        y += 4
        for line in wrap(step["body"], 12.5, inner):
            text(x + 18, y, line, 12.5, INK_SOFT)
            y += 18
        text(x + 18, step_y + step_h - 18, f"{step['tab']}  \u203a", 12.5,
             ACCENT_DARK, bold=True, va="bottom")

        if i < len(STEPS) - 1:
            text(x + card_w + gap / 2, step_y + step_h / 2, "\u203a", 28,
                 INK_FAINT, ha="center", va="center")

    # ---------- how to read what you see ----------
    text(MARGIN, 384, "HOW TO READ WHAT YOU SEE", 11.5, INK_FAINT, bold=True)

    gap = 22
    box_w = (W - 2 * MARGIN - 2 * gap) / 3
    box_y, box_h = 410, 256
    inner = box_w - 40
    for i in range(3):
        card(MARGIN + i * (box_w + gap), box_y, box_w, box_h)

    # -- card 1: scores --
    x = MARGIN + 20
    y = box_y + 20
    text(x, y, "Reading a score", 16, bold=True)
    y += 32
    for line in wrap(SCORE_TEXT, 12.5, inner):
        text(x, y, line, 12.5, INK_SOFT)
        y += 18
    y += 14
    chip_w, chip_h, chip_gap = 62, 40, 8
    for j, (label, grade, color, label_color) in enumerate(SCORE_CHIPS):
        cx = x + j * (chip_w + chip_gap)
        card(cx, y, chip_w, chip_h, color, radius=9)
        text(cx + chip_w / 2, y + chip_h / 2, label, 13.5, label_color,
             bold=True, ha="center", va="center")
        text(cx + chip_w / 2, y + chip_h + 6, f"Grade {grade}", 11.5, INK_SOFT,
             ha="center")
    y += chip_h + 36
    for line in wrap(SCORE_NOTE, 12, inner):
        text(x, y, line, 12, INK_FAINT)
        y += 17

    # -- card 2: violations and codes --
    x = MARGIN + box_w + gap + 20
    y = box_y + 20
    text(x, y, "Violations and codes", 16, bold=True)
    y += 34
    for name, color, meaning in FLAGS:
        ax.add_patch(Circle((x + 6, y + 8), 5.5, color=color, lw=0))
        text(x + 20, y, name, 12.5, bold=True)
        text(x + 20 + text_width(name, 12.5, True) + 8, y, meaning, 12.5, INK_SOFT)
        y += 24
    y += 14
    text(x, y, "COMMON CODES", 10.5, INK_FAINT, bold=True)
    y += 24
    for code, description, critical in CODES:
        color = CRITICAL_COLOR if critical else NONCRITICAL_COLOR
        ax.add_patch(Circle((x + 6, y + 8), 5.5, color=color, lw=0))
        text(x + 20, y, code, 12.5, bold=True)
        text(x + 66, y, description, 12.5, INK_SOFT)
        y += 25

    # -- card 3: good to know --
    x = MARGIN + 2 * (box_w + gap) + 20
    y = box_y + 20
    text(x, y, "Good to know", 16, bold=True)
    y += 34
    for note in NOTES:
        ax.add_patch(Circle((x + 4, y + 8), 3, color=INK_FAINT, lw=0))
        for line in wrap(note, 12.5, inner - 18):
            text(x + 18, y, line, 12.5, INK_SOFT)
            y += 18
        y += 9

    return rects


# ----------------------------------------------------------------------
# Tab jumping
# ----------------------------------------------------------------------
def _find_notebook(widget):
    while widget is not None:
        if isinstance(widget, ttk.Notebook):
            return widget
        widget = getattr(widget, "master", None)
    return None


def _go_to_tab(widget, keys):
    """Select the first tab whose title contains one of the keys (in order)."""
    notebook = _find_notebook(widget)
    if notebook is None:
        return False
    titles = [(tab, notebook.tab(tab, "text").lower()) for tab in notebook.tabs()]
    for key in keys:
        for tab, title in titles:
            if key in title:
                notebook.select(tab)
                return True
    return False


# ----------------------------------------------------------------------
# The panel
# ----------------------------------------------------------------------
def build_panel(parent, inspection_df=None):
    """Build the intro page. The data frame is not needed, it is accepted so
    that this tab is built the same way as the others."""
    frame = ttk.Frame(parent)

    fig = Figure(figsize=(11, 7), facecolor=BG)
    canvas = FigureCanvasTkAgg(fig, master=frame)
    widget = canvas.get_tk_widget()
    widget.pack(fill="both", expand=True)

    state = {"hover": None, "rects": []}

    def redraw():
        state["rects"] = render(fig, state["hover"])
        canvas.draw_idle()

    def step_at(event):
        if event.xdata is None or event.ydata is None:
            return None
        for x0, y0, x1, y1, index in state["rects"]:
            if x0 <= event.xdata <= x1 and y0 <= event.ydata <= y1:
                return index
        return None

    def on_motion(event):
        index = step_at(event)
        if index != state["hover"]:
            state["hover"] = index
            widget.config(cursor="hand2" if index is not None else "")
            redraw()

    def on_leave(_event):
        if state["hover"] is not None:
            state["hover"] = None
            widget.config(cursor="")
            redraw()

    def on_click(event):
        index = step_at(event)
        if index is not None:
            _go_to_tab(frame, STEPS[index]["keys"])

    canvas.mpl_connect("resize_event", lambda _event: redraw())
    canvas.mpl_connect("motion_notify_event", on_motion)
    canvas.mpl_connect("figure_leave_event", on_leave)
    canvas.mpl_connect("button_press_event", on_click)

    redraw()
    return frame


def main():
    root = tk.Tk()
    root.title("Intro")
    root.geometry("1100x720")
    build_panel(root).pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()