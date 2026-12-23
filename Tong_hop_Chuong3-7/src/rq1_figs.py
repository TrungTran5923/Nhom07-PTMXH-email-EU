"""RQ1 – bảng và hình theo outline (B09, B10, H07–H10) từ kết quả nhóm (thư mục results RQ1),
thêm kiểm tra độ nhạy Label Propagation 30 seed (igraph). Chỉ đọc kết quả của nhóm, không chạy lại Louvain/Infomap."""
import os, sys
SRC = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(SRC))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(REPO, "Trung_EDA_RQ3", "src"))
import sys, json, pickle, time
import numpy as np, pandas as pd, networkx as nx, igraph as ig
from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_mutual_info_score as AMI, adjusted_rand_score as ARI
from plot_style import *
from eu_core import load_raw, build_graphs, _to_ig

OUT = os.path.join(os.path.dirname(SRC), "out"); os.makedirs(OUT + "/fig", exist_ok=True); os.makedirs(OUT + "/tab", exist_ok=True); R1 = os.path.join(REPO, "data", "rq1_results")
ALG = ["Louvain", "Infomap", "Label Propagation"]
ACOL = {"Louvain": BLUE, "Infomap": ORANGE, "Label Propagation": AQUA}
runs = pd.read_csv(f"{R1}/community_runs.csv")
base = pd.read_csv(f"{R1}/random_baseline_runs.csv")
pairs = pd.read_csv(f"{R1}/community_stability_pairs.csv")
part = pd.read_csv(f"{R1}/community_partitions.csv")
lay = pd.read_csv(f"{R1}/community_layout.csv").set_index("node_id")
E, L = load_raw(os.path.join(REPO, "data", "email-Eu-core.txt.gz"), os.path.join(REPO, "data", "email-Eu-core-department-labels.txt.gz"))
D, U, Urc, dept = build_graphs(E, L)
assert len(part) == 1005 and (part.set_index("node_id").department == pd.Series(dept)).all()

# ---------------- B09, B10 (định dạng VN)
def ms(x, d=3): return f"{x.mean():.{d}f} ± {x.std():.{d}f}".replace(".", ",")
B09 = []
for a in ALG:
    r = runs[runs.algorithm == a]
    B09.append([a, str(len(r)), ms(r.communities, 1), ms(r.active_communities, 1), ms(r.Q), f"{r.runtime_sec.mean():.2f}".replace(".", ",")])
B10 = []
for a in ALG:
    r = runs[runs.algorithm == a]; b = base[base.algorithm == a]; pr = pairs[pairs.algorithm == a]
    B10.append([a, ms(r.NMI), ms(r.AMI), ms(r.ARI), ms(pr.pairwise_ARI)])
    B10.append([f"Baseline ({a})", f"{b.NMI.mean():.3f} (P95 {b.NMI.quantile(.95):.3f})".replace(".", ","),
                f"{b.AMI.mean():.3f} (P95 {b.AMI.quantile(.95):.3f})".replace(".", ","),
                f"{b.ARI.mean():.3f} (P95 {b.ARI.quantile(.95):.3f})".replace(".", ","), "—"])

# ---------------- Độ nhạy LPA: 30 seed, igraph (đồng bộ một bước), trên đồ thị hoạt động (bỏ 19 nút cô lập)
act = [n for n in sorted(U.nodes()) if U.degree(n) > 0]
g = _to_ig(U.subgraph(act).copy()); nids = g.vs["nid"]; y = np.array([dept[n] for n in nids])
lpa = []
for s in range(30):
    import random; random.seed(s); ig.set_random_number_generator(random)
    m = np.array(g.community_label_propagation().membership)
    lpa.append({"seed": s, "k": len(set(m)), "k_big": int((np.bincount(m) >= 5).sum()), "largest": int(np.bincount(m).max()),
                "Q": g.modularity(m), "NMI": NMI(y, m), "AMI": AMI(y, m), "ARI": ARI(y, m)})
LPA = pd.DataFrame(lpa)
print(LPA.describe().round(3).to_string())

# ---------------- Bảng cộng đồng × phòng ban (Louvain đại diện, seed 44)
a = part[part.is_isolate == 0]
ct = pd.crosstab(a.department, a.community_louvain)
dept_split = (ct > 0).sum(axis=1)            # số cộng đồng mỗi phòng ban rải vào
dom_share = ct.max(axis=1) / ct.sum(axis=1)  # tỷ lệ vào cộng đồng chính
com_depts = (ct > 0).sum(axis=0)             # số phòng ban mỗi cộng đồng gộp
purity = ct.max(axis=0) / ct.sum(axis=0)
big = ct.sum(axis=1).sort_values(ascending=False)
K1 = {"n_dept_one": int((dept_split == 1).sum()), "dept_ge80": int((dom_share >= 0.8).sum()), "n_dept": len(ct),
      "com_sizes": ct.sum(axis=0).sort_values(ascending=False).tolist(), "com_ndept": com_depts.loc[ct.sum(axis=0).sort_values(ascending=False).index].tolist(),
      "com_purity": purity.loc[ct.sum(axis=0).sort_values(ascending=False).index].round(3).tolist(),
      "pb14": (int(ct.loc[14].max()), int(ct.loc[14].sum()), float(purity[ct.loc[14].idxmax()])),
      "pb36_split": int(dept_split[36]), "pb4": (int(ct.loc[4].max()), int(ct.loc[4].sum()), int(dept_split[4]), float(purity[ct.loc[4].idxmax()])),
      "w_mean_dom": float((ct.max(axis=1)).sum() / ct.values.sum())}
print(K1)

# ---------------- H07: phân phối NMI, AMI, ARI qua 10 lần chạy và baseline
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
for ax, met in zip(axes, ["NMI", "AMI", "ARI"]):
    for i, a_ in enumerate(ALG):
        b = base[base.algorithm == a_][met].values; o = runs[runs.algorithm == a_][met].values
        ax.boxplot([b], positions=[i - 0.18], widths=0.28, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor="#d9d9d9", edgecolor="#9a9a9a"), medianprops=dict(color="#555"), whiskerprops=dict(color="#9a9a9a"), capprops=dict(color="#9a9a9a"))
        ax.boxplot([o], positions=[i + 0.18], widths=0.28, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=ACOL[a_], edgecolor=ACOL[a_], alpha=0.85), medianprops=dict(color="white"), whiskerprops=dict(color=ACOL[a_]), capprops=dict(color=ACOL[a_]))
        ax.scatter(np.full(len(o), i + 0.18) + np.random.default_rng(i).uniform(-0.06, 0.06, len(o)), o, s=10, color="#333", zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Louvain", "Infomap", "Label\nPropagation"]); ax.set_title(met); ax.axhline(0, color="#999", lw=0.8)
axes[0].set_ylabel("Mức khớp với nhãn phòng ban")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc="#d9d9d9", ec="#9a9a9a", label="Baseline xáo nhãn (10 seed × 100 lần)"), Patch(fc="#777", label="Quan sát (10 seed, màu theo thuật toán)")],
           loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9)
fig.suptitle("H07. NMI, AMI, ARI qua 10 lần chạy so với baseline bảo toàn kích thước nhóm", x=0.01, ha="left", fontweight="bold", fontsize=11)
footnote(fig, SOURCE + " Kết quả RQ1 của nhóm (Duy Hiếu); đánh giá trên đủ 1.005 nút, 19 nút cô lập là cộng đồng đơn.", y=-0.17)
fig.savefig(f"{OUT}/fig/H07_RQ1_khop_phong_ban.png"); plt.close(fig)

# ---------------- H08: độ ổn định (ARI giữa các cặp seed)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for i, a_ in enumerate(ALG):
    v = pairs[pairs.algorithm == a_].pairwise_ARI.values
    ax.boxplot([v], positions=[i], widths=0.45, patch_artist=True, showfliers=False, boxprops=dict(facecolor=ACOL[a_], edgecolor=ACOL[a_], alpha=0.8),
               medianprops=dict(color="white"), whiskerprops=dict(color=ACOL[a_]), capprops=dict(color=ACOL[a_]))
    ax.scatter(np.full(len(v), i) + np.random.default_rng(9 + i).uniform(-0.12, 0.12, len(v)), v, s=9, color="#333", zorder=3)
    ax.text(i, 1.06, f"TB {v.mean():.2f}".replace(".", ","), ha="center", fontsize=9, color=TEXT)
ax.set_xticks(range(3)); ax.set_xticklabels(ALG); ax.set_ylim(-0.05, 1.12); ax.set_ylabel("ARI giữa hai lần chạy (45 cặp seed)")
ax.set_title("H08. Độ ổn định giữa các lần chạy")
footnote(fig, SOURCE + " ARI = 1: hai lần chạy cho cùng phân hoạch. Label Propagation: 9/10 lần gộp toàn bộ TPLT lớn nhất thành một cộng đồng, nên ARI giữa các lần cao nhưng không mang thông tin.")
fig.savefig(f"{OUT}/fig/H08_RQ1_on_dinh.png"); plt.close(fig)

# ---------------- H09: cộng đồng × phòng ban (Louvain seed 44), 15 phòng ban lớn nhất + nhóm còn lại
top = list(big.index[:15]); comorder = list(ct.sum(axis=0).sort_values(ascending=False).index)
M = ct.loc[top, comorder].copy(); M.loc["Còn lại"] = ct.drop(index=top)[comorder].sum()
Mr = M.div(M.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(8, 6.4))
im = ax.imshow(Mr.values, cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
for i in range(Mr.shape[0]):
    for j in range(Mr.shape[1]):
        v = Mr.values[i, j]
        if v >= 0.05: ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else TEXT)
ax.set_xticks(range(len(comorder))); ax.set_xticklabels([f"C{k + 1}\n({int(ct[c].sum())})" for k, c in enumerate(comorder)], fontsize=8)
ax.set_yticks(range(len(Mr))); ax.set_yticklabels([f"PB {d} ({int(ct.loc[d].sum())})" for d in top] + [f"27 PB còn lại ({int(M.loc['Còn lại'].sum())})"], fontsize=8)
ax.set_xlabel("Cộng đồng Louvain (số người), sắp theo kích thước"); ax.set_ylabel("Phòng ban (số người không cô lập)")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("Tỷ lệ người của phòng ban vào cộng đồng", fontsize=8.5)
ax.set_title("H09. Đối chiếu cộng đồng Louvain × phòng ban (15 phòng ban lớn nhất)")
footnote(fig, SOURCE + " Louvain seed 44 (phân hoạch đại diện, dùng làm đầu vào RQ2). Mỗi hàng cộng lại bằng 100%; chỉ ghi ô ≥ 5%.")
fig.savefig(f"{OUT}/fig/H09_RQ1_cong_dong_x_phong_ban.png"); plt.close(fig)

# ---------------- H10: cùng bố cục, tô theo phòng ban và theo cộng đồng
lcc = max(nx.connected_components(U), key=len); nodes = sorted(lcc)
POS = nx.forceatlas2_layout(U.subgraph(nodes).copy(), max_iter=300, seed=7, scaling_ratio=2.0, gravity=1.0)
xy = np.array([POS[n] for n in nodes]); deg = np.array([U.degree(n) for n in nodes]); sz = 4 + 60 * (deg / deg.max()) ** 0.8
pal10 = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
top8 = list(big.index[:8]); cdep = np.array([pal10[top8.index(dept[n])] if dept[n] in top8 else "#cfcfcf" for n in nodes])
pc = part.set_index("node_id").community_louvain; ccom = np.array([pal10[comorder.index(pc[n]) % 8] for n in nodes])
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
eds = np.array([(POS[u][0], POS[u][1], POS[v][0], POS[v][1]) for u, v in U.subgraph(nodes).edges()])
from matplotlib.collections import LineCollection
for ax, col, tt in [(axes[0], cdep, "(a) Màu theo phòng ban (8 lớn nhất, còn lại xám)"), (axes[1], ccom, "(b) Màu theo cộng đồng Louvain (8 cộng đồng)")]:
    ax.add_collection(LineCollection(eds.reshape(-1, 2, 2), colors="#9a9a9a", linewidths=0.12, alpha=0.08))
    o = np.argsort(col != "#cfcfcf"); ax.scatter(xy[o, 0], xy[o, 1], s=sz[o], c=col[o], linewidths=0.2, edgecolors="white", zorder=3)
    ax.set_title(tt, fontsize=10); ax.set_axis_off(); ax.set_aspect("equal")
from matplotlib.lines import Line2D
axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color=pal10[i], label=f"PB {d}") for i, d in enumerate(top8)] + [Line2D([], [], marker="o", ls="", color="#cfcfcf", label="Còn lại")],
               loc="lower left", fontsize=7.5, ncol=3)
axes[1].legend(handles=[Line2D([], [], marker="o", ls="", color=pal10[i], label=f"C{i + 1}") for i in range(8)], loc="lower left", fontsize=7.5, ncol=4)
fig.suptitle("H10. Cùng một bố cục mạng: phòng ban so với cộng đồng", x=0.01, ha="left", fontweight="bold", fontsize=11)
footnote(fig, SOURCE + " TPLT lớn nhất 986 nút; phân hoạch từ kết quả RQ1 của nhóm; kích thước nút theo bậc. Bố cục ForceAtlas2 (seed 7), dùng chung với H05.")
fig.savefig(f"{OUT}/fig/H10_RQ1_phong_ban_vs_cong_dong.png"); plt.close(fig)

pickle.dump({"B09": B09, "B10": B10, "LPA30": LPA, "K1": K1, "runs": runs, "base": base, "pairs": pairs, "comorder": comorder}, open(f"{OUT}/rq1.pkl", "wb"))
with pd.ExcelWriter(f"{OUT}/tab/RQ1_tables_tong_hop.xlsx") as w:
    pd.DataFrame(B09, columns=["Thuật toán", "Số lần chạy", "Số cộng đồng (gồm 19 nút đơn)", "Số cộng đồng hoạt động", "Q", "Thời gian (giây)"]).to_excel(w, "B09", index=False)
    pd.DataFrame(B10, columns=["Thuật toán / baseline", "NMI", "AMI", "ARI", "ARI giữa các lần chạy"]).to_excel(w, "B10", index=False)
    LPA.to_excel(w, "LPA_30_seed_igraph", index=False)
    ct.to_excel(w, "Cong_dong_x_phong_ban")
print("ok")
