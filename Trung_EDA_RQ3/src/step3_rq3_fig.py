"""Bước 3 – Hình RQ3: H15 (LCC/n0), H16 (Global Efficiency), H17 (Static vs Adaptive), PL (độ nhạy hai chiều)."""
import os, sys
SRC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
OUT = os.path.join(os.path.dirname(SRC), "out"); DATA = os.path.join(os.path.dirname(os.path.dirname(SRC)), "data")
os.makedirs(os.path.join(OUT, "fig"), exist_ok=True); os.makedirs(os.path.join(OUT, "tab"), exist_ok=True)
import sys, pickle
sys.path
import numpy as np, pandas as pd
from plot_style import *

r = pickle.load(open(f"{OUT}/rq3.pkl", "rb"))
SUM, SUM_R = r["SUM"], r["SUM_R"]
NOTE = " Phép chiếu vô hướng OR, n₀ = 1.005 cố định. Random: trung bình 50 lần, dải = phân vị 5–95."

def panel(ax, S, col, modes=("static",), band=True, ylab=""):
    rd = S[S.strategy == "random"].sort_values("fraction")
    x = rd.fraction * 100
    if band:
        ax.fill_between(x, rd[f"{col}_p05"], rd[f"{col}_p95"], color=BLUE, alpha=0.18, lw=0)
    ax.plot(x, rd[f"{col}_mean"], color=BLUE, ls="-", label="Random")
    for strat in ["degree", "betweenness"]:
        for mode in modes:
            s = S[(S.strategy == strat) & (S["mode"] == mode)].sort_values("fraction")
            lab = STRAT_LABEL[strat] + ("" if len(modes) == 1 else (" – Static" if mode == "static" else " – Adaptive"))
            ax.plot(s.fraction * 100, s[f"{col}_mean"], color=STRAT_COLOR[strat], ls=MODE_STYLE[mode], label=lab)
    ax.set_xlabel("Tỷ lệ nút bị loại (%)"); ax.set_ylabel(ylab)
    ax.set_xlim(0, 50); ax.set_ylim(bottom=0)

# H15
fig, ax = plt.subplots(figsize=(6.6, 4.3))
panel(ax, SUM, "LCC", ylab="LCC / n₀")
ax.axhline(0.5, color="#9a9a9a", lw=1, ls=":"); ax.text(50, 0.51, "LCC/n₀ = 0,5", ha="right", fontsize=7.5, color=TEXT2)
ax.set_ylim(0, 1.0); ax.set_title("H15. LCC/n₀ theo tỷ lệ nút bị loại (Static)")
ax.legend(loc="lower left", fontsize=8.5)
footnote(fig, SOURCE + NOTE); fig.savefig(f"{OUT}/fig/H15_LCC_static.png"); plt.close(fig)

# H16
fig, ax = plt.subplots(figsize=(6.6, 4.3))
panel(ax, SUM, "E", ylab="Hiệu quả toàn mạng E_glob")
ax.set_title("H16. Hiệu quả toàn mạng theo tỷ lệ nút bị loại (Static)")
ax.legend(loc="upper right", fontsize=8.5)
footnote(fig, SOURCE + NOTE + f" E_glob ban đầu = {r['E0']:.3f}".replace(".", ","))
fig.savefig(f"{OUT}/fig/H16_Eglob_static.png"); plt.close(fig)

# H17: 2 panel (LCC, Eglob), Static nét liền / Adaptive nét đứt
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
panel(axes[0], SUM, "LCC", modes=("static", "adaptive"), band=False, ylab="LCC / n₀")
axes[0].set_ylim(0, 1.0); axes[0].set_title("(a) LCC / n₀")
panel(axes[1], SUM, "E", modes=("static", "adaptive"), band=False, ylab="E_glob")
axes[1].set_title("(b) Hiệu quả toàn mạng")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("H17. So sánh chế độ Static (nét liền) và Adaptive (nét đứt)", x=0.01, ha="left", fontweight="bold", fontsize=11, color=TEXT)
footnote(fig, SOURCE + " Adaptive: tính lại thứ hạng sau MỖI nút bị loại. Phép chiếu OR, n₀ = 1.005.", y=-0.04)
fig.subplots_adjust(bottom=0.2); fig.savefig(f"{OUT}/fig/H17_static_vs_adaptive.png"); plt.close(fig)

# Phụ lục: độ nhạy phép chiếu hai chiều
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, S, ttl in [(axes[0], SUM, "(a) Phép chiếu OR (chính)"), (axes[1], SUM_R, "(b) Phép chiếu hai chiều (độ nhạy)")]:
    panel(ax, S, "LCC", modes=("static", "adaptive"), band=True, ylab="LCC / n₀")
    ax.set_ylim(0, 1.0); ax.set_title(ttl)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("PL-H17b. Độ nhạy của RQ3 theo cách chiếu đồ thị", x=0.01, ha="left", fontweight="bold", fontsize=11, color=TEXT)
footnote(fig, SOURCE + " Hai chiều: chỉ giữ cặp có email theo cả hai hướng (229 nút cô lập, LCC ban đầu 776). Random hai chiều: 20 lần.", y=-0.04)
fig.subplots_adjust(bottom=0.2); fig.savefig(f"{OUT}/fig/PL_H17b_do_nhay_hai_chieu.png"); plt.close(fig)
print("ok")
