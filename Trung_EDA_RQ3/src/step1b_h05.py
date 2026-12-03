"""H05 bản xem trước (Python, ForceAtlas2 của networkx) – bản chính thức làm bằng Gephi."""
import os, sys
SRC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
OUT = os.path.join(os.path.dirname(SRC), "out"); DATA = os.path.join(os.path.dirname(os.path.dirname(SRC)), "data")
os.makedirs(os.path.join(OUT, "fig"), exist_ok=True); os.makedirs(os.path.join(OUT, "tab"), exist_ok=True)
import sys, pickle; sys.path
import numpy as np, networkx as nx
from plot_style import *
d = pickle.load(open(f"{OUT}/eda.pkl", "rb"))
U, dept, sizes = d["U"], d["dept"], d["sizes"]
G = U.subgraph(max(nx.connected_components(U), key=len)).copy()
pos = nx.forceatlas2_layout(G, max_iter=300, seed=7, scaling_ratio=2.0, gravity=1.0)
top8 = list(sizes.index[:8])
pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
cmap = {dp: pal[i] for i, dp in enumerate(top8)}
nodes = list(G.nodes())
col = [cmap.get(dept[n], "#c8c8c8") for n in nodes]
deg = np.array([G.degree(n) for n in nodes]); sz = 4 + 60 * (deg / deg.max()) ** 0.8
order = np.argsort([dept[n] in cmap for n in nodes])  # xám vẽ trước
fig, ax = plt.subplots(figsize=(8, 8))
nx.draw_networkx_edges(G, pos, ax=ax, width=0.15, alpha=0.08, edge_color="#9a9a9a")
xy = np.array([pos[n] for n in nodes])
ax.scatter(xy[order, 0], xy[order, 1], s=sz[order], c=np.array(col)[order], linewidths=0.4, edgecolors="white", zorder=3)
for i, dp in enumerate(top8):
    ax.scatter([], [], s=40, c=pal[i], label=f"PB {dp} ({sizes[dp]} người)")
ax.scatter([], [], s=40, c="#c8c8c8", label="34 phòng ban còn lại")
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, title="Phòng ban (8 lớn nhất)", title_fontsize=8.5)
ax.set_axis_off(); ax.set_title("H05. Mạng email-Eu-core – màu theo phòng ban, kích thước theo bậc")
footnote(fig, SOURCE + " Phép chiếu vô hướng OR, TPLT lớn nhất (986 nút). Bố cục ForceAtlas2 (bản xem trước bằng Python).")
fig.savefig(f"{OUT}/fig/H05_preview_python.png"); plt.close(fig)
print("ok")
