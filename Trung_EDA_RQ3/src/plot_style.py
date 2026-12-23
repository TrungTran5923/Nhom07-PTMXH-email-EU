"""Kiểu hình chung cho paper – PNG 300 dpi, nền trắng, lưới nhạt, palette đã kiểm định (dataviz reference)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# màu theo CHIẾN LƯỢC (cố định xuyên suốt H15–H17): Random, Degree, Betweenness
STRAT_COLOR = {"random": BLUE, "degree": ORANGE, "betweenness": AQUA}
STRAT_LABEL = {"random": "Random", "degree": "Degree", "betweenness": "Betweenness"}
MODE_STYLE = {"static": "-", "adaptive": "--"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
    "lines.linewidth": 2,
})

SOURCE = "Nguồn: email-Eu-core, Stanford SNAP (Leskovec và cộng sự, 2007; Yin và cộng sự, 2017). Nhóm 07 tính toán."


def footnote(fig, text=SOURCE, y=-0.02):
    import textwrap
    width = int(fig.get_figwidth() * 15.5)
    fig.text(0.01, y, "\n".join(textwrap.wrap(text, width)), fontsize=7.5, color=TEXT2, ha="left", va="top")
