"""H05 (bản xem trước Python), H02 (quy trình), H18 (sơ đồ tích hợp)."""
import os, sys
SRC = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(SRC))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(REPO, "Trung_EDA_RQ3", "src"))
import sys, pickle
import numpy as np, pandas as pd, networkx as nx
from matplotlib.patches import FancyBboxPatch
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from plot_style import *
from eu_core import load_raw, build_graphs
OUT = os.path.join(os.path.dirname(SRC), "out"); os.makedirs(OUT + "/fig", exist_ok=True); os.makedirs(OUT + "/tab", exist_ok=True)
E, L = load_raw(os.path.join(REPO, "data", "email-Eu-core.txt.gz"), os.path.join(REPO, "data", "email-Eu-core-department-labels.txt.gz"))
D, U, Urc, dept = build_graphs(E, L)
sizes = pd.Series(dept).value_counts()

# ---------------- H05
lcc = sorted(max(nx.connected_components(U), key=len))
POS = nx.forceatlas2_layout(U.subgraph(lcc).copy(), max_iter=300, seed=7, scaling_ratio=2.0, gravity=1.0)
pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
top8 = list(sizes.index[:8]); xy = np.array([POS[n] for n in lcc]); deg = np.array([U.degree(n) for n in lcc])
col = np.array([pal[top8.index(dept[n])] if dept[n] in top8 else "#cfcfcf" for n in lcc]); sz = 4 + 70 * (deg / deg.max()) ** 0.8
fig, ax = plt.subplots(figsize=(9, 7))
eds = np.array([(POS[u][0], POS[u][1], POS[v][0], POS[v][1]) for u, v in U.subgraph(lcc).edges()])
ax.add_collection(LineCollection(eds.reshape(-1, 2, 2), colors="#9a9a9a", linewidths=0.12, alpha=0.08))
o = np.argsort(col != "#cfcfcf"); ax.scatter(xy[o, 0], xy[o, 1], s=sz[o], c=col[o], linewidths=0.3, edgecolors="white", zorder=3)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=pal[i], label=f"PB {d} ({sizes[d]} người)") for i, d in enumerate(top8)] +
          [Line2D([], [], marker="o", ls="", color="#cfcfcf", label="34 phòng ban còn lại")], loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5)
ax.set_axis_off(); ax.set_aspect("equal")
ax.set_title("H05. Mạng email-Eu-core: màu theo 8 phòng ban lớn nhất, kích thước theo bậc")
footnote(fig, SOURCE + " TPLT lớn nhất 986 nút, phép chiếu OR; bố cục ForceAtlas2 (seed 7). Bản xem trước bằng Python; bản chính thức xuất từ Gephi cùng thiết lập.")
fig.savefig(f"{OUT}/fig/H05_mang_tong_the.png"); plt.close(fig)

# ---------------- hộp vẽ sơ đồ
def box(ax, x, y, w, h, title, lines, fc="#ffffff", ec="#9aa4b2", lw=1.2, tc=TEXT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", fc=fc, ec=ec, lw=lw))
    ax.text(x + 0.012, y + h - 0.03, title, fontsize=9.5, fontweight="bold", color=tc, va="top")
    ax.text(x + 0.012, y + h - 0.075, "\n".join(lines), fontsize=7.6, color=TEXT2, va="top", linespacing=1.35)
def arrow(ax, x1, y1, x2, y2, text=None, style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle=style, color="#6b7280", lw=1.3, linestyle=ls))
    if text: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.018, text, ha="center", fontsize=7.8, color=TEXT2)

# ---------------- H02 quy trình
fig, ax = plt.subplots(figsize=(11, 5.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
box(ax, 0.01, 0.62, 0.17, 0.32, "1. Dữ liệu gốc", ["SNAP email-Eu-core", "2 tệp .txt.gz", "25.571 cạnh, 42 PB"])
box(ax, 0.205, 0.62, 0.22, 0.32, "2. Kiểm tra, xử lý (B06)", ["T06 đối chiếu SNAP", "Loại 642 self-loop", "Chiếu OR + hai chiều", "→ thư mục processed/"], fc="#eef4fd", ec=BLUE)
box(ax, 0.455, 0.62, 0.2, 0.32, "3. EDA (mục 4)", ["step1_eda.py", "B08, H03–H06", "→ EDA_tables.xlsx", "→ .gexf cho Gephi"])
box(ax, 0.685, 0.62, 0.3, 0.32, "Notebook tổng hợp", ["Nhom07_email_EU_EDA_RQ3_Trung.ipynb", "Chạy lại toàn bộ trên Colab ~5 phút", "Repo: github.com/TrungTran5923/", "Nhom07-PTMXH-email-EU"], fc="#f6f6f2")
box(ax, 0.01, 0.08, 0.3, 0.4, "4. RQ1 – Community", ["Louvain, Infomap (igraph), LPA", "10 seed (42–51) × 100 baseline", "→ B09, B10, H07–H10", "→ community_partitions.csv", "Độ nhạy: LPA 30 seed (igraph)"])
box(ax, 0.345, 0.08, 0.3, 0.4, "5. RQ2 – Bridge (rq2.py)", ["Degree, Betweenness, Participation,", "Constraint, Articulation Points", "Spearman, Jaccard Top-K", "→ B11, H11–H14, RQ2_tables.xlsx"])
box(ax, 0.68, 0.08, 0.305, 0.4, "6. RQ3 – Robustness", ["step2_rq3.py, step3_rq3_fig.py", "Random ×50, Degree, Betweenness", "Static / Adaptive, 0–50%", "→ B12, H15–H17, RQ3_tables.xlsx"])
arrow(ax, 0.18, 0.78, 0.205, 0.78); arrow(ax, 0.425, 0.78, 0.455, 0.78)
for x in (0.16, 0.495, 0.83): arrow(ax, 0.315, 0.62, x, 0.48)
arrow(ax, 0.31, 0.28, 0.345, 0.28)
arrow(ax, 0.645, 0.28, 0.68, 0.28)
ax.set_title("H02. Quy trình xử lý và thí nghiệm: từ dữ liệu gốc đến bảng, hình", loc="left")
footnote(fig, "Mũi tên ngang ở hàng dưới: phân hoạch RQ1 là đầu vào Participation (RQ2); Top-K của RQ2 được so với thứ tự loại bỏ ở RQ3. Môi trường: Python 3, NetworkX 3.7, python-igraph 1.0 (RQ1 Infomap: igraph 0.11.9), pandas, Matplotlib. Seed ghi trong B07. Nhóm 07.", y=0.0)
fig.savefig(f"{OUT}/fig/H02_quy_trinh.png"); plt.close(fig)

# ---------------- H18 tích hợp
r1 = pickle.load(open(f"{OUT}/rq1.pkl", "rb")); r2 = pickle.load(open(f"{OUT}/rq2.pkl", "rb")); r3 = pickle.load(open(os.path.join(REPO, "Trung_EDA_RQ3", "out", "rq3.pkl"), "rb"))
runs = r1["runs"]; K1 = r1["K1"]
def m(a, c): return f"{runs[runs.algorithm == a][c].mean():.2f}".replace(".", ",")
B = r3["B12"].set_index(["Chiến lược", "Chế độ"])
fc = lambda s, md: f"{B.loc[(s, md), 'Tỷ lệ loại để LCC/n0 < 0,5'] * 100:.0f}%"
SP = r2["SP"]; CR = r2["CROSS"].set_index("Chỉ số")
fig, ax = plt.subplots(figsize=(11, 5.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
box(ax, 0.01, 0.56, 0.3, 0.36, "RQ1 · Cộng đồng ≈ phòng ban?", [f"Louvain: 8 cộng đồng, Q = {m('Louvain', 'Q')}", f"NMI {m('Louvain', 'NMI')} · AMI {m('Louvain', 'AMI')} · ARI {m('Louvain', 'ARI')}", f"Infomap: NMI {m('Infomap', 'NMI')}, ổn định nhất", "Baseline NMI ≈ 0,08 (p ≈ 0,01)", f"PB 14: {K1['pb14'][0]}/{K1['pb14'][1]} người vào 1 cộng đồng"], fc="#eef4fd", ec=BLUE)
box(ax, 0.345, 0.56, 0.3, 0.36, "RQ2 · Ai là cầu nối?", [f"ρ(Degree, Betweenness) = {SP.loc['Degree', 'Betweenness']:.2f}".replace(".", ","), f"ρ(Participation, Betweenness) = {SP.loc['Participation', 'Betweenness']:.2f}".replace(".", ","), f"Top-20 nối khác PB {CR.loc['Betweenness', 'Top-20 TB']:.0%} (còn lại {CR.loc['Betweenness', 'Còn lại TB']:.0%})",
    f"{len(r2['AP'])} articulation point, mỗi điểm tách 1–4 nút", "PB 36 có 7/20 nút Top-20 Betweenness"], fc="#fff4ec", ec=ORANGE)
box(ax, 0.68, 0.56, 0.305, 0.36, "RQ3 · Mạng bền đến đâu?", [f"Mạng vỡ một nửa: Random {fc('random', 'static')}", f"Degree {fc('degree', 'static')} · Betweenness {fc('betweenness', 'static')}", f"Betweenness Adaptive {fc('betweenness', 'adaptive')}", "Mất 10% cầu nối → hiệu quả còn 56%", "(Random: 79%)"], fc="#e9f8f3", ec=AQUA)
arrow(ax, 0.31, 0.72, 0.345, 0.72)
arrow(ax, 0.645, 0.72, 0.68, 0.72)
box(ax, 0.06, 0.07, 0.88, 0.28, "Mạch chung: gom theo phòng ban, liên thông nhờ số ít người nối các nhóm",
    ["Cộng đồng gộp các phòng ban gần nhau (8 cộng đồng so với 42 phòng ban), PB 36 rải ra 7/8 cộng đồng.",
     "Người đứng đầu Degree/Betweenness/Constraint trùng nhau nhiều và đều nối xuyên phòng ban; Participation chọn nhóm khác.",
     "Loại đúng những người này làm mạng vỡ nhanh nhất; loại theo Participation gây hại ít hơn (vỡ một nửa ở 38%)."], fc="#f6f6f2", ec="#6b7280", lw=1.4)
for x in (0.16, 0.495, 0.83): arrow(ax, x, 0.56, x, 0.35)
ax.set_title("H18. Sơ đồ tích hợp kết quả RQ1 → RQ2 → RQ3", loc="left")
footnote(fig, SOURCE + " Mũi tên ngang: phân hoạch RQ1 là đầu vào RQ2; Top-K của RQ2 so với thứ tự loại bỏ ở RQ3.", y=0.0)
fig.savefig(f"{OUT}/fig/H18_tich_hop.png"); plt.close(fig)
print("ok")
