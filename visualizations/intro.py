"""
Guide page: what the inspection scores mean, and a lookup for violation codes.

Place this file in the visualizations/ folder.

Add it to main.py (two small edits):
    from visualizations import intro                       # with the other imports
    self._add_panel("Scores & codes",                      # before the other _add_panel calls
                    lambda parent: intro.build_panel(parent, self.inspection_data))

The code lookup is built from the shared inspection data (VIOLATION CODE,
VIOLATION DESCRIPTION and CRITICAL FLAG columns), so it always matches the
other tabs. Run on its own:   python intro.py   (loads nothing: shows scores only)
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
# Look (same palette as the cuisine tab)
# ----------------------------------------------------------------------
_CMAP = matplotlib.colormaps["YlOrRd"]
BG = "#FFFFFF"
CARD = "#FAF6F2"
CARD_SELECTED = "#F5EBE1"
INK = "#2B2622"
INK_SOFT = "#6F665F"
INK_FAINT = "#A39A93"
ACCENT = to_hex(_CMAP(0.60))


# ----------------------------------------------------------------------
# Content (edit the words here)
# ----------------------------------------------------------------------
TITLE = "Scores and codes"

SCORE_TITLE = "What the scores mean"
# (range shown in the chip, grade text, chip color, chip text color)
SCORE_ROWS = [
    ("\u226413", "Grade A", "#63A91F", "#2B2622"),
    ("14\u201327", "Grade B", "#F7D85C", "#2B2622"),
    ("28+", "Grade C", "#7A0000", "white"),
]
SCORE_NOTE = "Grades N, Z and P mean not graded yet."

CRITICAL_COLOR = "#CC6B4E"      # same colors as the violation tab
NONCRITICAL_COLOR = "#4385A5"
FLAG_TITLE = "Critical or not?"
FLAGS = [
    ("Critical", CRITICAL_COLOR,
     "Most likely to make people sick, like food at the wrong temperature or mice."),
    ("Not critical", NONCRITICAL_COLOR,
     "General upkeep, like dirty surfaces."),
    ("Not applicable", INK_FAINT,
     "Other rules, like tobacco sales."),
]

LOOKUP_TITLE = "Violation code lookup"
LOOKUP_HINT = "Type a code (like 04L) or a word (like mice)."

def _pick_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Arial", "DejaVu Sans"):
        if name in available:
            return name
    return "DejaVu Sans"


FONT = _pick_font()


# ----------------------------------------------------------------------
# Violation code table (pure data, no windows)
# ----------------------------------------------------------------------
def build_code_table(df):
    """
    One row per violation code from the shared inspection data:
    [{"code": "04L", "flag": "Critical", "description": "..."}, ...] sorted by code.
    The most common description and flag are used when a code has several.
    Returns [] if the needed columns are missing.
    """
    need = ["VIOLATION CODE", "VIOLATION DESCRIPTION", "CRITICAL FLAG"]
    if df is None or any(column not in df.columns for column in need):
        return []

    data = df[need].dropna(subset=["VIOLATION CODE"]).copy()
    data["VIOLATION CODE"] = data["VIOLATION CODE"].astype(str).str.strip()
    data = data[data["VIOLATION CODE"] != ""]
    data["VIOLATION DESCRIPTION"] = (
        data["VIOLATION DESCRIPTION"].fillna("").astype(str)
        .str.replace(r"\s+", " ", regex=True).str.strip()
    )
    data["CRITICAL FLAG"] = data["CRITICAL FLAG"].astype(str).str.strip()

    # Count each (code, description) and (code, flag) pair once, then take the top
    descriptions = (data[data["VIOLATION DESCRIPTION"] != ""]
                    .groupby(["VIOLATION CODE", "VIOLATION DESCRIPTION"]).size()
                    .reset_index(name="n")
                    .sort_values("n", ascending=False)
                    .drop_duplicates("VIOLATION CODE")
                    .set_index("VIOLATION CODE")["VIOLATION DESCRIPTION"])
    flags = (data[data["CRITICAL FLAG"].isin(("Critical", "Not Critical", "Not Applicable"))]
             .groupby(["VIOLATION CODE", "CRITICAL FLAG"]).size()
             .reset_index(name="n")
             .sort_values("n", ascending=False)
             .drop_duplicates("VIOLATION CODE")
             .set_index("VIOLATION CODE")["CRITICAL FLAG"])

    rows = []
    for code in sorted(data["VIOLATION CODE"].unique()):
        flag = flags.get(code, "")
        rows.append({
            "code": code,
            "flag": {"Not Critical": "Not critical",
                     "Not Applicable": "Not applicable"}.get(flag, flag),
            "description": descriptions.get(code, "No description available."),
        })
    return rows


def filter_codes(rows, query):
    """Rows whose code or description contains the text (ignoring case)."""
    query = query.strip().casefold()
    if not query:
        return list(rows)
    return [row for row in rows
            if query in row["code"].casefold()
            or query in row["description"].casefold()]


# ----------------------------------------------------------------------
# Left side: the score explanation, drawn as a picture
# ----------------------------------------------------------------------
W, H = 390, 500  # design size; scaled to fit the available space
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


def render_scores(fig):
    """Draw the score explanation onto `fig`, scaled to its size (top-left)."""
    fig.clear()
    fig.set_facecolor(BG)
    width_px, height_px = fig.get_size_inches() * fig.dpi
    scale = max(min(width_px / W, height_px / H), 0.4)

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, width_px / scale)
    ax.set_ylim(height_px / scale, 0)  # y grows downward, content hugs the top

    def points(size):
        return size * scale * 72 / fig.dpi

    def text(x, y, string, size, color=INK, bold=False, ha="left", va="top"):
        return ax.text(x, y, string, fontsize=points(size), color=color,
                       fontweight="bold" if bold else "normal", ha=ha, va=va,
                       fontfamily=FONT)

    def box(x, y, w, h, color, radius=12):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=0, facecolor=color))

    pad = 26
    inner = W - 2 * pad
    box(0, 0, W, H, CARD, radius=16)

    y = pad
    text(pad, y, SCORE_TITLE, 19, bold=True)
    y += 46
    for label, grade, color, label_color in SCORE_ROWS:
        box(pad, y, 76, 36, color, radius=9)
        text(pad + 38, y + 18, label, 14, label_color, bold=True, ha="center", va="center")
        text(pad + 94, y + 18, grade, 14, INK, va="center")
        y += 46

    y += 6
    ax.plot([pad, W - pad], [y, y], color="#E6DDD4", linewidth=1)
    y += 22
    text(pad, y, FLAG_TITLE, 17, bold=True)
    y += 34
    for name, color, meaning in FLAGS:
        ax.add_patch(Circle((pad + 6, y + 9), 6, color=color, lw=0))
        text(pad + 22, y, name, 14, bold=True)
        y += 24
        for line in wrap(meaning, 12.5, inner - 22):
            text(pad + 22, y, line, 12.5, INK_SOFT)
            y += 18
        y += 12

    text(pad, H - pad, SCORE_NOTE, 11.5, INK_FAINT, va="bottom")
    return fig


# ----------------------------------------------------------------------
# Right side: the searchable code list
# ----------------------------------------------------------------------
def _setup_styles(parent):
    """Custom ttk styles (names start with Ref.) so other tabs are not affected."""
    try:
        style = ttk.Style(parent)
        style.configure("Ref.TFrame", background=BG)
        style.configure("RefCard.TFrame", background=CARD)
        style.configure("Ref.TLabel", background=BG, foreground=INK, font=(FONT, 10))
        style.configure("RefTitle.TLabel", background=BG, foreground=INK,
                        font=(FONT, 20, "bold"))
        style.configure("RefHead.TLabel", background=BG, foreground=INK,
                        font=(FONT, 15, "bold"))
        style.configure("RefHint.TLabel", background=BG, foreground=INK_SOFT,
                        font=(FONT, 10))
        style.configure("RefCount.TLabel", background=BG, foreground=INK_FAINT,
                        font=(FONT, 9))
        style.configure("RefDetailTitle.TLabel", background=CARD, foreground=INK,
                        font=(FONT, 14, "bold"))
        style.configure("RefDetail.TLabel", background=CARD, foreground=INK_SOFT,
                        font=(FONT, 12))
        style.configure("Ref.Treeview", rowheight=28, font=(FONT, 10),
                        background=BG, fieldbackground=BG, foreground=INK,
                        borderwidth=0)
        style.configure("Ref.Treeview.Heading", font=(FONT, 10, "bold"),
                        foreground=INK_SOFT)
        style.map("Ref.Treeview",
                  background=[("selected", CARD_SELECTED)],
                  foreground=[("selected", INK)])
    except tk.TclError:
        pass  # worst case: default look


def _build_lookup(parent, rows):
    """The search box, the code list and the detail card."""
    frame = ttk.Frame(parent, style="Ref.TFrame")

    ttk.Label(frame, text=LOOKUP_TITLE, style="RefHead.TLabel").pack(anchor="w")
    ttk.Label(frame, text=LOOKUP_HINT, style="RefHint.TLabel").pack(
        anchor="w", pady=(2, 8))

    if not rows:
        ttk.Label(frame, text="Violation codes are not available in the loaded data.",
                  style="RefHint.TLabel").pack(anchor="w", pady=20)
        return frame

    search_var = tk.StringVar()
    entry = ttk.Entry(frame, textvariable=search_var, font=(FONT, 12))
    entry.pack(fill="x")
    count_var = tk.StringVar()
    ttk.Label(frame, textvariable=count_var, style="RefCount.TLabel").pack(
        anchor="w", pady=(4, 6))

    # ---- code list ----
    list_frame = ttk.Frame(frame, style="Ref.TFrame")
    list_frame.pack(fill="both", expand=True)
    tree = ttk.Treeview(list_frame, columns=("code", "flag", "description"),
                        show="headings", selectmode="browse", style="Ref.Treeview")
    tree.heading("code", text="Code", anchor="w")
    tree.heading("flag", text="Type", anchor="w")
    tree.heading("description", text="What it means", anchor="w")
    tree.column("code", width=70, stretch=False, anchor="w")
    tree.column("flag", width=100, stretch=False, anchor="w")
    tree.column("description", width=420, stretch=True, anchor="w")
    tree.tag_configure("Critical", foreground=CRITICAL_COLOR)
    tree.tag_configure("Not critical", foreground=NONCRITICAL_COLOR)
    tree.tag_configure("Not applicable", foreground=INK_SOFT)
    scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    tree.pack(side="left", fill="both", expand=True)

    # ---- detail card ----
    detail = ttk.Frame(frame, style="RefCard.TFrame", padding=(16, 12))
    detail.pack(fill="x", pady=(10, 0))
    detail_title = ttk.Label(detail, style="RefDetailTitle.TLabel")
    detail_title.pack(anchor="w")
    detail_text = ttk.Label(detail, style="RefDetail.TLabel", justify="left",
                            wraplength=560)
    detail_text.pack(anchor="w", pady=(4, 0))
    detail.bind("<Configure>",
                lambda event: detail_text.config(wraplength=max(220, event.width - 40)))

    by_code = {row["code"]: row for row in rows}

    def show(row):
        if row is None:
            detail_title.config(text="No matching code")
            detail_text.config(text="Try a different code or word.")
            return
        flag = f"  \u00b7  {row['flag']}" if row["flag"] else ""
        detail_title.config(text=f"{row['code']}{flag}")
        detail_text.config(text=row["description"])

    def populate(query=""):
        tree.delete(*tree.get_children())
        matches = filter_codes(rows, query)
        for row in matches:
            tree.insert("", "end", iid=row["code"],
                        values=(row["code"], row["flag"], row["description"]),
                        tags=(row["flag"],))
        count_var.set(f"{len(matches)} of {len(rows)} codes")
        if matches:
            tree.selection_set(matches[0]["code"])
            tree.see(matches[0]["code"])
        show(matches[0] if matches else None)

    def on_select(_event=None):
        selected = tree.selection()
        if selected:
            show(by_code.get(selected[0]))

    tree.bind("<<TreeviewSelect>>", on_select)
    search_var.trace_add("write", lambda *_args: populate(search_var.get()))
    entry.bind("<Escape>", lambda _event: search_var.set(""))
    populate()
    return frame


# ----------------------------------------------------------------------
# The panel
# ----------------------------------------------------------------------
def build_panel(parent, inspection_df=None):
    """Build the guide page. The shared inspection data feeds the code lookup."""
    _setup_styles(parent)
    frame = ttk.Frame(parent, style="Ref.TFrame")

    ttk.Label(frame, text=TITLE, style="RefTitle.TLabel").pack(
        anchor="w", padx=22, pady=(16, 14))

    body = ttk.Frame(frame, style="Ref.TFrame")
    body.pack(fill="both", expand=True, padx=22, pady=(0, 18))

    # left: what the scores mean
    figure = Figure(figsize=(3.9, 5.0), facecolor=BG)
    canvas = FigureCanvasTkAgg(figure, master=body)
    canvas.get_tk_widget().pack(side="left", fill="y")
    canvas.mpl_connect("resize_event",
                       lambda _event: (render_scores(figure), canvas.draw_idle()))
    render_scores(figure)

    # right: code lookup
    try:
        rows = build_code_table(inspection_df)
    except Exception:  # never let a data quirk break the whole app
        rows = []
    _build_lookup(body, rows).pack(side="left", fill="both", expand=True, padx=(26, 0))
    return frame


def main():
    root = tk.Tk()
    root.title("Scores and codes")
    root.geometry("1150x700")
    build_panel(root).pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()
