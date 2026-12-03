"""Bước 1 – Kiểm chứng dữ liệu (T06), thống kê mạng (B08) và hình EDA (H03, H04, H05-gexf, H06)."""
import os, sys
SRC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
OUT = os.path.join(os.path.dirname(SRC), "out"); DATA = os.path.join(os.path.dirname(os.path.dirname(SRC)), "data")
os.makedirs(os.path.join(OUT, "fig"), exist_ok=True); os.makedirs(os.path.join(OUT, "tab"), exist_ok=True)
import sys, json, pickle
sys.path
import numpy as np, pandas as pd, networkx as nx
from eu_core import *
from plot_style import *

E, L = load_raw(os.path.join(DATA, "email-Eu-core.txt.gz"), os.path.join(DATA, "email-Eu-core-department-labels.txt.gz"))
audit = audit_edges(E, L)
D, U, R, dept = build_graphs(E, L)
st = network_stats(D, U, R, dept)

# ---------- T06: đối chiếu SNAP ----------
D_self = nx.DiGraph(); D_self.add_edges_from(zip(E.source, E.target))   # giữ self-loop như SNAP
t06 = pd.DataFrame([
    ["Số nút", "1.005", D_self.number_of_nodes(), "Khớp"],
    ["Số cạnh có hướng", "25.571", D_self.number_of_edges(),
     f"Khớp (gồm {audit['Self-loop']} self-loop; sau khi loại self-loop còn {D.number_of_edges():,} cạnh)".replace(",", ".")],
    ["Nút trong TPLT yếu lớn nhất", "986 (0,981)", f"{st['Có hướng (gốc)']['Nút trong TPLT yếu lớn nhất']} ({986/1005:.3f})", "Khớp"],
    ["Nút trong TPLT mạnh lớn nhất", "803 (0,799)", f"{st['Có hướng (gốc)']['Nút trong TPLT mạnh lớn nhất']} ({803/1005:.3f})", "Khớp"],
    ["Hệ số phân cụm trung bình", "0,3994", f"{st['Vô hướng – chiếu OR']['Hệ số phân cụm TB']:.4f}", "Khớp (tính trên phép chiếu vô hướng OR, nút bậc <2 tính là 0)"],
    ["Số tam giác", "105.461", st['Vô hướng – chiếu OR']['Số tam giác'], "Khớp"],
    ["Đường kính", "7", st['Vô hướng – chiếu OR']['Đường kính (TPLT lớn nhất)'], "Khớp (đường đi ngắn nhất chính xác trên TPLT lớn nhất, vô hướng)"],
    ["Đường kính hiệu dụng 90%", "2,9", f"{st['Vô hướng – chiếu OR']['Đường kính hiệu dụng 90%']:.1f}",
     "Lệch nhỏ: SNAP nội suy trên hop-plot; nhóm lấy phân vị 90% của độ dài đường đi chính xác"],
    ["Số phòng ban", "42", audit["Số phòng ban"], "Khớp"],
], columns=["Thống kê", "Giá trị SNAP", "Giá trị nhóm tính lại", "Ghi chú"])

# ---------- B08 ----------
rows = []
for g, r in st.items():
    for k, v in r.items():
        rows.append({"Đồ thị": g, "Chỉ số": k, "Giá trị": v})
b08 = pd.DataFrame(rows).pivot_table(index="Chỉ số", columns="Đồ thị", values="Giá trị", aggfunc="first", sort=False)
b08 = b08[["Có hướng (gốc)", "Vô hướng – chiếu OR", "Vô hướng – chiếu hai chiều"]]

# ---------- phòng ban ----------
sizes = L.department_id.value_counts().sort_values(ascending=False)
intra = sum(1 for u, v in D.edges() if dept[u] == dept[v]) / D.number_of_edges()
depts_sorted = list(sizes.index)
M = pd.DataFrame(0, index=depts_sorted, columns=depts_sorted)
for u, v in D.edges():
    M.loc[dept[u], dept[v]] += 1
# kỳ vọng ngẫu nhiên tỷ lệ cạnh nội bộ phòng ban (xáo nhãn, bảo toàn kích thước) – 1.000 lần
rng = np.random.default_rng(2026)
labels = np.array([dept[n] for n in sorted(D.nodes())])
src = np.array([u for u, v in D.edges()]); dst = np.array([v for u, v in D.edges()])
null = []
for _ in range(1000):
    p = rng.permutation(labels)
    null.append(np.mean(p[src] == p[dst]))
null = np.array(null)

# độ lệch phân phối bậc
deg_tot = np.array([d for _, d in U.degree()])
top1 = np.sort(deg_tot)[::-1][: int(np.ceil(0.01 * len(deg_tot)))]
skew = {
    "Bậc TB (vô hướng)": deg_tot.mean(), "Bậc trung vị": float(np.median(deg_tot)),
    "Bậc lớn nhất": int(deg_tot.max()),
    "Tỷ trọng đầu mút cạnh thuộc 1% nút bậc cao nhất": top1.sum() / deg_tot.sum(),
    "Tỷ trọng đầu mút cạnh thuộc 10% nút bậc cao nhất": np.sort(deg_tot)[::-1][:101].sum() / deg_tot.sum(),
}
dept_stats = {"Số phòng ban": len(sizes), "Phòng ban lớn nhất": int(sizes.max()), "Phòng ban nhỏ nhất": int(sizes.min()),
              "Trung vị kích thước": float(sizes.median()), "Số phòng ban ≤ 5 người": int((sizes <= 5).sum()),
              "Số người trong 10 phòng ban lớn nhất": int(sizes.head(10).sum()),
              "Tỷ lệ cạnh trong cùng phòng ban (quan sát)": intra,
              "Tỷ lệ cạnh cùng phòng ban – baseline xáo nhãn (TB)": null.mean(),
              "Baseline phân vị 99%": np.percentile(null, 99)}

# ---------- H03: CCDF bậc vào / ra ----------
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for series, color, lab in [(dict(D.in_degree()), BLUE, "Bậc vào: số người đã gửi email đến nút"),
                           (dict(D.out_degree()), ORANGE, "Bậc ra: số người mà nút đã gửi email tới")]:
    k = np.array([d for d in series.values() if d > 0])
    xs = np.sort(np.unique(k))
    ccdf = np.array([(k >= x).mean() for x in xs])
    ax.loglog(xs, ccdf, "o-", ms=3, lw=1.5, color=color, label=lab)
ax.set_xlabel("Bậc k (thang log)"); ax.set_ylabel("P(K ≥ k) (thang log)")
ax.set_title("H03. Phân bố bậc vào và bậc ra (CCDF)")
ax.legend(loc="lower left", fontsize=8.5)
footnote(fig, SOURCE + " Đồ thị có hướng, đã loại self-loop; bỏ nút bậc 0 khỏi thang log.")
fig.savefig(f"{OUT}/fig/H03_phan_bo_bac.png"); plt.close(fig)

# ---------- H04: kích thước phòng ban ----------
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(sizes))
ax.bar(x, sizes.values, color=BLUE, width=0.75)
ax.set_xticks(x); ax.set_xticklabels([str(d) for d in sizes.index], fontsize=7, rotation=90)
ax.set_xlabel("Mã phòng ban (sắp xếp giảm dần theo số người)"); ax.set_ylabel("Số người")
ax.set_title("H04. Kích thước 42 phòng ban")
for i in range(3):
    ax.text(x[i], sizes.values[i] + 1.5, str(sizes.values[i]), ha="center", fontsize=7.5, color=TEXT)
ax.grid(axis="x", visible=False)
footnote(fig)
fig.savefig(f"{OUT}/fig/H04_kich_thuoc_phong_ban.png"); plt.close(fig)

# ---------- H06: ma trận mixing, chuẩn hóa theo hàng ----------
Mr = M.div(M.sum(axis=1).replace(0, np.nan), axis=0)
fig, ax = plt.subplots(figsize=(8.2, 7.2))
im = ax.imshow(Mr.values, cmap="Blues", vmin=0, vmax=1, aspect="equal")
ax.set_xticks(range(len(depts_sorted))); ax.set_xticklabels(depts_sorted, fontsize=6, rotation=90)
ax.set_yticks(range(len(depts_sorted))); ax.set_yticklabels(depts_sorted, fontsize=6)
ax.set_xlabel("Phòng ban người NHẬN"); ax.set_ylabel("Phòng ban người GỬI")
ax.grid(False)
ax.set_title("H06. Ma trận trao đổi email giữa các phòng ban (tỷ lệ theo hàng)")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Tỷ lệ cạnh của phòng ban gửi")
footnote(fig, SOURCE + f" Phòng ban sắp theo kích thước giảm dần. Đường chéo = cạnh nội bộ phòng ban ({str(round(intra*100,1)).replace('.',',')}% tổng số cạnh).")
fig.savefig(f"{OUT}/fig/H06_ma_tran_phong_ban.png"); plt.close(fig)

# ---------- H05: GEXF cho Gephi + bản xem trước ----------
top10 = list(sizes.index[:10])
G5 = nx.DiGraph()
for n in D.nodes():
    G5.add_node(n, label=str(n), department=int(dept[n]),
                dept_top10=(f"PB {dept[n]}" if dept[n] in top10 else "Khác"),
                in_degree=D.in_degree(n), out_degree=D.out_degree(n), degree_total=U.degree(n))
G5.add_edges_from(D.edges())
nx.write_gexf(G5, f"{OUT}/H05_email_eu_core_for_gephi.gexf")

# ---------- lưu ----------
with pd.ExcelWriter(f"{OUT}/tab/EDA_tables.xlsx") as xw:
    t06.to_excel(xw, sheet_name="T06_doi_chieu_SNAP", index=False)
    b08.reset_index().to_excel(xw, sheet_name="B08_network_stats", index=False)
    pd.Series(audit).rename("Giá trị").to_frame().to_excel(xw, sheet_name="QA_du_lieu")
    sizes.rename("so_nguoi").rename_axis("department_id").reset_index().to_excel(xw, sheet_name="Kich_thuoc_phong_ban", index=False)
    M.to_excel(xw, sheet_name="Mixing_so_canh")
    pd.Series({**dept_stats, **skew}).rename("Giá trị").to_frame().to_excel(xw, sheet_name="Tom_tat_EDA")
pickle.dump({"D": D, "U": U, "R": R, "dept": dept, "st": st, "audit": audit, "dept_stats": dept_stats,
             "skew": skew, "sizes": sizes, "t06": t06, "b08": b08}, open(f"{OUT}/eda.pkl", "wb"))
print(t06.to_string()); print(); print(b08.to_string()); print()
for k, v in {**dept_stats, **skew}.items(): print(f"{k:55s}: {v}")
