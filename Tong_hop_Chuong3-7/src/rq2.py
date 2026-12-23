"""RQ2 – nút cầu nối và tính nhất quán giữa các chỉ số (B11, H11–H14) + nối sang RQ3.
Đồ thị: phép chiếu vô hướng OR, đã loại self-loop, 1.005 nút (cùng quy ước B06). Phân hoạch: Louvain seed 44 từ RQ1 của nhóm."""
import os, sys
SRC = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(SRC))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(REPO, "Trung_EDA_RQ3", "src"))
import sys, pickle, time
import numpy as np, pandas as pd, networkx as nx
from scipy.stats import spearmanr, mannwhitneyu
from plot_style import *
from eu_core import load_raw, build_graphs, _to_ig, lcc_size, global_efficiency

OUT = os.path.join(os.path.dirname(SRC), "out"); os.makedirs(OUT + "/fig", exist_ok=True); os.makedirs(OUT + "/tab", exist_ok=True)
E, L = load_raw(os.path.join(REPO, "data", "email-Eu-core.txt.gz"), os.path.join(REPO, "data", "email-Eu-core-department-labels.txt.gz"))
D, U, Urc, dept = build_graphs(E, L)
part = pd.read_csv(os.path.join(REPO, "data", "rq1_results", "community_partitions.csv")).set_index("node_id")
com = part.community_louvain.to_dict(); com_im = part.community_infomap.to_dict()
nodes = sorted(U.nodes()); n0 = len(nodes)
act = [n for n in nodes if U.degree(n) > 0]

def participation(G, lab):
    P = {}
    for i in G.nodes():
        k = G.degree(i)
        if k == 0: P[i] = np.nan; continue
        cnt = pd.Series([lab[j] for j in G.neighbors(i)]).value_counts().values
        P[i] = 1 - ((cnt / k) ** 2).sum()
    return P

g = _to_ig(U)
t = time.perf_counter()
btw = dict(zip(g.vs["nid"], g.betweenness(directed=False)))
norm = (n0 - 1) * (n0 - 2) / 2
F = pd.DataFrame(index=nodes)
F["department"] = pd.Series(dept)
F["community"] = pd.Series(com)
F["degree"] = pd.Series(dict(U.degree()))
F["betweenness"] = pd.Series(btw) / norm
F["participation"] = pd.Series(participation(U, com))
F["participation_pb"] = pd.Series(participation(U, dept))
F["participation_infomap"] = pd.Series(participation(U, com_im))
cons = nx.constraint(U.subgraph(act))
F["constraint"] = pd.Series(cons)
ap = set(nx.articulation_points(U))
F["articulation"] = [int(n in ap) for n in nodes]
F["cross_dept"] = [np.nan if U.degree(i) == 0 else sum(dept[j] != dept[i] for j in U.neighbors(i)) / U.degree(i) for i in nodes]
F["cross_com"] = [np.nan if U.degree(i) == 0 else sum(com[j] != com[i] for j in U.neighbors(i)) / U.degree(i) for i in nodes]
print("tính chỉ số:", round(time.perf_counter() - t, 1), "giây; articulation points:", sorted(ap))

# đối chiếu Betweenness với NetworkX (đã chuẩn hóa)
chk = nx.betweenness_centrality(U, normalized=True)
print("max |igraph - networkx| betweenness:", max(abs(F.betweenness[n] - chk[n]) for n in nodes))

# điểm xếp hạng: lớn = cầu nối hơn; Constraint đảo dấu (thấp = nhiều cơ hội môi giới)
IDX = {"Degree": "degree", "Betweenness": "betweenness", "Participation": "participation", "Constraint (đảo)": "constraint"}
def score(col): return -F[col] if col == "constraint" else F[col]
def topk(col, K):
    s = score(col).loc[act]
    return [n for n, _ in sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))][:K]

A = F.loc[act]
names = list(IDX)
SP = pd.DataFrame(index=names, columns=names, dtype=float)
for a in names:
    for b in names:
        SP.loc[a, b] = spearmanr(score(IDX[a]).loc[act], score(IDX[b]).loc[act]).statistic
JAC = {}
for K in (10, 20, 50):
    J = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            sa, sb = set(topk(IDX[a], K)), set(topk(IDX[b], K)); J.loc[a, b] = len(sa & sb) / len(sa | sb)
    JAC[K] = J
COMMON = {K: {(a, b): len(set(topk(IDX[a], K)) & set(topk(IDX[b], K))) for a in names for b in names} for K in (10, 20)}

# cross-dept: Top-20 mỗi chỉ số so với phần còn lại
CROSS = []
for nm, col in IDX.items():
    t20 = topk(col, 20); rest = [n for n in act if n not in t20]
    x, y = F.loc[t20, "cross_dept"], F.loc[rest, "cross_dept"]
    CROSS.append({"Chỉ số": nm, "Top-20 TB": x.mean(), "Top-20 trung vị": x.median(), "Còn lại TB": y.mean(), "Còn lại trung vị": y.median(),
                  "p (Mann–Whitney, một phía)": mannwhitneyu(x, y, alternative="greater").pvalue,
                  "Số PB trong Top-20": F.loc[t20, "department"].nunique(), "Top-20 thuộc PB 36": int((F.loc[t20, "department"] == 36).sum())})
CROSS = pd.DataFrame(CROSS); print(CROSS.round(3).to_string())

# độ nhạy Participation theo phân hoạch
PSENS = {"rho Louvain–phòng ban": spearmanr(A.participation, A.participation_pb).statistic,
         "rho Louvain–Infomap": spearmanr(A.participation, A.participation_infomap).statistic,
         "Jaccard Top-20 Louvain–phòng ban": len(set(topk("participation", 20)) & set(topk("participation_pb", 20))) / len(set(topk("participation", 20)) | set(topk("participation_pb", 20))),
         "Jaccard Top-20 Louvain–Infomap": len(set(topk("participation", 20)) & set(topk("participation_infomap", 20))) / len(set(topk("participation", 20)) | set(topk("participation_infomap", 20)))}
print(PSENS)

# ngoại lệ: hub nội bộ (Degree Top-10% nhưng Participation thấp hơn trung vị) và cầu nối thuần (Degree ≤ trung vị nhưng Betweenness Top-10%)
dq90, dmed = A.degree.quantile(0.9), A.degree.median(); bq90 = A.betweenness.quantile(0.9); pmed = A.participation.median()
hub_in = A[(A.degree >= dq90) & (A.participation < pmed)].sort_values("degree", ascending=False)
pure = A[(A.degree <= dmed) & (A.betweenness >= bq90)].sort_values("betweenness", ascending=False)
# gợi ý minh họa thêm: thứ hạng chênh lớn giữa Degree và Betweenness trong Top-50
rk = A[["degree", "betweenness", "participation"]].rank(ascending=False, method="average")
print("hub nội bộ:", len(hub_in), "cầu nối thuần:", len(pure))

# B11: Top-10 theo từng chỉ số
B11 = []
for r in range(10):
    row = [str(r + 1)]
    for nm, col in IDX.items():
        n = topk(col, 10)[r]; v = F.loc[n, col]
        row += [f"{n} (PB {F.loc[n, 'department']})", (f"{v:.3f}" if col != "degree" else str(int(v))).replace(".", ",")]
    B11.append(row)
TOP20 = pd.DataFrame({nm: [f"{n} (PB {F.loc[n, 'department']})" for n in topk(col, 20)] for nm, col in IDX.items()})
TOP20.index = range(1, 21)

# ---------------- RQ2 → RQ3: loại bỏ theo Participation và theo Constraint (Static), so với RQ3
r3 = pickle.load(open(os.path.join(REPO, "Trung_EDA_RQ3", "out", "rq3.pkl"), "rb"))
fr = np.round(np.arange(0, 0.501, 0.01), 2)
def sim_order(order):
    g0 = _to_ig(U); gg = g0.copy(); out = []; done = 0
    for k in sorted(set(int(round(f * n0)) for f in fr)):
        while done < k:
            gg.delete_vertices(gg.vs.find(nid=order[done]).index); done += 1
        out.append({"fraction": round(k / n0, 2), "LCC_n0": lcc_size(gg) / n0, "Eglob": global_efficiency(gg, n0)})
    return pd.DataFrame(out)
def full_order(col):
    s = score(col).fillna(-np.inf)
    return [n for n, _ in sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))]
EXTRA = {"participation": sim_order(full_order("participation")), "constraint": sim_order(full_order("constraint"))}
for k, d in EXTRA.items():
    fc = d.fraction[d.LCC_n0 < 0.5]; print(k, "R=", round(d.LCC_n0.mean(), 3), "f_c=", fc.iloc[0] if len(fc) else ">0,5",
                                          "LCC@10/20", round(d.LCC_n0[d.fraction == 0.10].item(), 3), round(d.LCC_n0[d.fraction == 0.20].item(), 3),
                                          "E/E0@10", round(d.Eglob[d.fraction == 0.10].item() / r3["E0"], 3))

# chồng lấp Top-K cầu nối với người bị loại đầu ở RQ3 (Degree Static, Betweenness Adaptive)
rem = r3.get("removed") or {}
OV3 = {}
ordD = full_order("degree"); ordB = full_order("betweenness")
try:
    import eu_core
    ba = eu_core.simulate(U, "betweenness", "adaptive", fractions=[0, 0.05], measure_eff=False).attrs["removed"]
except Exception as ex:
    ba = []
for nm, col in IDX.items():
    for K in (20, 50):
        s = set(topk(col, K))
        OV3[(nm, K)] = {"Degree Static": len(s & set(ordD[:K])) / K, "Betweenness Adaptive": len(s & set(ba[:K])) / K if len(ba) >= K else np.nan}
print(pd.DataFrame(OV3).T.round(2))

# ---------------- HÌNH
def fv(x, d=2): return f"{x:.{d}f}".replace(".", ",")
# H11 Spearman
fig, ax = plt.subplots(figsize=(5.6, 4.6))
im = ax.imshow(SP.values.astype(float), cmap="Blues", vmin=0, vmax=1); ax.grid(False)
for i in range(4):
    for j in range(4):
        v = SP.values[i, j]; ax.text(j, i, fv(v), ha="center", va="center", color="white" if v > 0.6 else TEXT, fontsize=10)
ax.set_xticks(range(4)); ax.set_xticklabels(names, rotation=20, ha="right"); ax.set_yticks(range(4)); ax.set_yticklabels(names)
fig.colorbar(im, ax=ax, fraction=0.04).set_label("ρ Spearman", fontsize=9)
ax.set_title("H11. Tương quan hạng Spearman giữa các chỉ số cầu nối")
footnote(fig, SOURCE + " 986 nút có bậc > 0; xếp hạng trung bình cho giá trị trùng. Constraint đã đảo dấu (thấp = nhiều cơ hội môi giới) để cùng chiều với các chỉ số khác.")
fig.savefig(f"{OUT}/fig/H11_RQ2_spearman.png"); plt.close(fig)

# H12 Jaccard Top-10 và Top-20
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6)); fig.subplots_adjust(wspace=0.55)
for ax, K in zip(axes, (10, 20)):
    J = JAC[K].values.astype(float); ax.imshow(J, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    for i in range(4):
        for j in range(4):
            c = COMMON[K][(names[i], names[j])]; ax.text(j, i, f"{fv(J[i, j])}\n({c}/{K})", ha="center", va="center", color="white" if J[i, j] > 0.6 else TEXT, fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5); ax.set_yticks(range(4)); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_title(f"({'a' if K == 10 else 'b'}) Top-{K}", fontsize=10)
fig.suptitle("H12. Độ trùng Top-K giữa các chỉ số (Jaccard; số nút chung trong ngoặc)", x=0.01, ha="left", fontweight="bold", fontsize=11)
footnote(fig, SOURCE + " Hòa điểm khi lấy Top-K: ID nút nhỏ hơn đứng trước.")
fig.savefig(f"{OUT}/fig/H12_RQ2_trung_topk.png"); plt.close(fig)

# H13 cross-dept: Top-20 so với còn lại
fig, ax = plt.subplots(figsize=(9, 4.2))
cols = {"Degree": ORANGE, "Betweenness": AQUA, "Participation": BLUE, "Constraint (đảo)": "#6a4ce2"}
pos = 0; ticks = []
for nm, col in IDX.items():
    t20 = topk(col, 20); rest = [n for n in act if n not in t20]
    for j, (grp, c, lab) in enumerate([(t20, cols[nm], "Top-20"), (rest, "#cfcfcf", "Còn lại")]):
        v = F.loc[grp, "cross_dept"].values
        ax.boxplot([v], positions=[pos + j * 0.42], widths=0.36, patch_artist=True, showfliers=False, boxprops=dict(facecolor=c, edgecolor=c), medianprops=dict(color="white" if j == 0 else "#555"),
                   whiskerprops=dict(color="#999"), capprops=dict(color="#999"))
        if j == 0: ax.scatter(np.full(len(v), pos) + np.random.default_rng(int(pos * 10)).uniform(-0.08, 0.08, len(v)), v, s=8, color="#333", zorder=3)
    ticks.append(pos + 0.21); pos += 1.3
ax.set_xticks(ticks); ax.set_xticklabels([f"{nm}\nTop-20 | còn lại" for nm in IDX]); ax.set_ylabel("Tỷ lệ hàng xóm ở phòng ban khác"); ax.set_ylim(0, 1.05)
ax.set_title("H13. Tỷ lệ kết nối xuyên phòng ban: Top-20 của từng chỉ số so với phần còn lại")
footnote(fig, SOURCE + " Tỷ lệ = số hàng xóm thuộc phòng ban khác / bậc. Hộp xám: 966 nút còn lại (bậc > 0).")
fig.savefig(f"{OUT}/fig/H13_RQ2_xuyen_phong_ban.png"); plt.close(fig)

# H14 mạng nổi bật nút cầu nối (cùng bố cục H05/H10)
lcc = sorted(max(nx.connected_components(U), key=len))
POS = nx.forceatlas2_layout(U.subgraph(lcc).copy(), max_iter=300, seed=7, scaling_ratio=2.0, gravity=1.0)
comorder = list(pd.Series(com).loc[act].value_counts().index)
pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
xy = np.array([POS[n] for n in lcc]); b = F.loc[lcc, "betweenness"].values; sz = 3 + 900 * (b / b.max())
col = np.array([pal[comorder.index(com[n]) % 8] for n in lcc])
fig, ax = plt.subplots(figsize=(8.5, 7.2))
from matplotlib.collections import LineCollection
eds = np.array([(POS[u][0], POS[u][1], POS[v][0], POS[v][1]) for u, v in U.subgraph(lcc).edges()])
ax.add_collection(LineCollection(eds.reshape(-1, 2, 2), colors="#9a9a9a", linewidths=0.12, alpha=0.07))
o = np.argsort(b); ax.scatter(xy[o, 0], xy[o, 1], s=sz[o], c=col[o], alpha=0.85, linewidths=0.4, edgecolors="white", zorder=3)
for n in topk("betweenness", 10):
    ax.annotate(str(n), POS[n], xytext=(5, 5), textcoords="offset points", fontsize=8.5, fontweight="bold", color=TEXT,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#999", lw=0.5, alpha=0.85), zorder=5)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=pal[i], label=f"C{i + 1}") for i in range(8)], loc="lower left", fontsize=8, ncol=4, title="Cộng đồng Louvain", title_fontsize=8)
ax.set_axis_off(); ax.set_aspect("equal")
ax.set_title("H14. Mạng với nút cầu nối nổi bật: kích thước theo Betweenness, nhãn = ID Top-10")
footnote(fig, SOURCE + " TPLT lớn nhất 986 nút, bố cục ForceAtlas2 (seed 7) như H05, H10. ID nút ẩn danh; không suy ra danh tính hay vai trò thực.")
fig.savefig(f"{OUT}/fig/H14_RQ2_mang_cau_noi.png"); plt.close(fig)

# PL: Participation theo 2 phân hoạch (độ nhạy)
fig, ax = plt.subplots(figsize=(5.4, 4.6))
ax.scatter(A.participation, A.participation_pb, s=8, color=BLUE, alpha=0.5)
for n in topk("betweenness", 10): ax.scatter(F.loc[n, "participation"], F.loc[n, "participation_pb"], s=40, facecolor="none", edgecolor=ORANGE, lw=1.5)
ax.plot([0, 1], [0, 1], color="#999", ls=":", lw=1)
ax.set_xlabel("Participation theo cộng đồng Louvain"); ax.set_ylabel("Participation theo phòng ban"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_title("PL-H12b. Participation theo hai phân hoạch")
footnote(fig, SOURCE + f" ρ Spearman = {fv(PSENS['rho Louvain–phòng ban'])}. Vòng cam: Top-10 Betweenness.")
fig.savefig(f"{OUT}/fig/PL_H12b_participation_hai_phan_hoach.png"); plt.close(fig)

# PL: RQ3 mở rộng – loại theo Participation và Constraint
S = r3["SUM"]
fig, ax = plt.subplots(figsize=(8, 4.4))
for st, c, lab in [("random", BLUE, "Random (TB 50 lần)"), ("degree", ORANGE, "Degree"), ("betweenness", AQUA, "Betweenness")]:
    s = S[(S.strategy == st) & (S["mode"] == "static")].sort_values("fraction"); ax.plot(s.fraction * 100, s.LCC_mean, color=c, label=lab)
ax.plot(EXTRA["participation"].fraction * 100, EXTRA["participation"].LCC_n0, color="#6a4ce2", ls="-.", label="Participation (Louvain)")
ax.plot(EXTRA["constraint"].fraction * 100, EXTRA["constraint"].LCC_n0, color="#8a5a00", ls=":", label="Constraint thấp trước")
ax.axhline(0.5, color=TEXT2, ls=":", lw=1); ax.set_xlim(0, 50); ax.set_ylim(0, 1); ax.set_xlabel("Tỷ lệ nút bị loại (%)"); ax.set_ylabel("LCC / n₀")
ax.legend(loc="lower left", fontsize=8.5); ax.set_title("PL-H17c. Loại bỏ theo các chỉ số cầu nối của RQ2 (Static)")
footnote(fig, SOURCE + " Phép chiếu OR, n₀ = 1.005, phá hòa theo ID nút.")
fig.savefig(f"{OUT}/fig/PL_H17c_loai_theo_chi_so_RQ2.png"); plt.close(fig)

pickle.dump({"F": F, "SP": SP, "JAC": JAC, "COMMON": COMMON, "CROSS": CROSS, "PSENS": PSENS, "hub_in": hub_in, "pure": pure, "B11": B11, "TOP20": TOP20,
             "AP": sorted(ap), "EXTRA": EXTRA, "OV3": OV3, "topk": {nm: topk(col, 50) for nm, col in IDX.items()}}, open(f"{OUT}/rq2.pkl", "wb"))
with pd.ExcelWriter(f"{OUT}/tab/RQ2_tables.xlsx") as w:
    pd.DataFrame(B11, columns=["Hạng"] + sum([[f"{nm} – ID (PB)", f"{nm} – giá trị"] for nm in IDX], [])).to_excel(w, "B11_Top10", index=False)
    TOP20.to_excel(w, "Top20_PL")
    SP.round(3).to_excel(w, "Spearman")
    for K in (10, 20, 50): JAC[K].round(3).to_excel(w, f"Jaccard_Top{K}")
    CROSS.round(4).to_excel(w, "Xuyen_phong_ban", index=False)
    pd.Series(PSENS).round(3).to_excel(w, "Do_nhay_Participation")
    hub_in.to_excel(w, "Ngoai_le_hub_noi_bo"); pure.to_excel(w, "Ngoai_le_cau_noi_thuan")
    F.to_excel(w, "Chi_so_tung_nut")
    pd.DataFrame(OV3).T.to_excel(w, "Trung_voi_RQ3")
    for k, d in EXTRA.items(): d.to_excel(w, f"RQ3_loai_theo_{k}", index=False)
print("ok")
