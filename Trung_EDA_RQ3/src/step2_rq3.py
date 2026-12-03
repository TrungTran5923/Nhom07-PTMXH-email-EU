"""Bước 2 – RQ3: độ bền mạng khi loại bỏ nút.
Thiết kế (chốt cho B07):
  - Đồ thị: phép chiếu vô hướng OR, đủ 1.005 nút (gồm 19 nút cô lập), n0 = 1.005 cố định.
  - Chiến lược: Random (50 seed: 0–49), Degree, Betweenness (igraph, chính xác, vô hướng, không trọng số).
  - Chế độ: Static (xếp hạng 1 lần), Adaptive (xếp hạng lại sau MỖI nút bị loại – không xấp xỉ theo lô).
  - Phá hòa: điểm bằng nhau → ID nút nhỏ hơn bị loại trước.
  - Mốc: 0–50% bước 1% (51 mốc). Thước đo: LCC/n0 (TPLT lớn nhất của đồ thị vô hướng = TPLT yếu), E_glob mẫu số n0(n0−1).
  - Kiểm tra độ nhạy: phép chiếu hai chiều (reciprocal).
"""
import os, sys
SRC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
OUT = os.path.join(os.path.dirname(SRC), "out"); DATA = os.path.join(os.path.dirname(os.path.dirname(SRC)), "data")
os.makedirs(os.path.join(OUT, "fig"), exist_ok=True); os.makedirs(os.path.join(OUT, "tab"), exist_ok=True)
import sys, pickle, time, json
sys.path
import numpy as np, pandas as pd, networkx as nx
from eu_core import *
from eu_core import _to_ig

d = pickle.load(open(f"{OUT}/eda.pkl", "rb"))
U, R, dept = d["U"], d["R"], d["dept"]
N0 = U.number_of_nodes()
FR = np.round(np.arange(0, 0.501, 0.01), 2)
N_RANDOM = 50

# --- kiểm chứng igraph vs networkx (betweenness, E_glob) trên mạng gốc ---
g0 = _to_ig(U)
bt_ig = dict(zip(g0.vs["nid"], g0.betweenness(directed=False)))
bt_nx = nx.betweenness_centrality(U, normalized=False)
max_diff = max(abs(bt_ig[n] - bt_nx[n]) for n in U.nodes())
e_ig = global_efficiency(g0, N0); e_nx = nx.global_efficiency(U)
check = {"max|betweenness igraph − networkx|": max_diff, "E_glob igraph": e_ig, "E_glob networkx": e_nx}
print(check)

def run_all(G, tag, n_random=N_RANDOM):
    res, times, orders = [], {}, {}
    for strat in ["degree", "betweenness"]:
        for mode in ["static", "adaptive"]:
            df = simulate(G, strat, mode, FR, n0=N0)
            df["graph"] = tag; res.append(df)
            times[(strat, mode)] = df.attrs["seconds"]; orders[(strat, mode)] = df.attrs["removed"]
            print(f"  [{tag}] {strat:12s} {mode:8s} {df.attrs['seconds']:7.1f}s  LCC@10%={df.loc[df.fraction.round(2)==0.10,'LCC_n0'].item():.3f}")
    t = time.perf_counter()
    for s in range(n_random):
        df = simulate(G, "random", "static", FR, seed=s, n0=N0)
        df["graph"] = tag; res.append(df)
    times[("random", "static")] = (time.perf_counter() - t) / n_random
    return pd.concat(res, ignore_index=True), times, orders

print("== Phép chiếu OR (chính)")
RES, TIMES, ORDERS = run_all(U, "OR")
RES["fraction"] = RES.fraction.round(2)
print("== Phép chiếu hai chiều (độ nhạy)")
RES_R, TIMES_R, ORDERS_R = run_all(R, "RECIP", n_random=20)
RES_R["fraction"] = RES_R.fraction.round(2)

# --- tóm tắt ---
def summarize(res):
    rows = []
    for (strat, mode), g in res.groupby(["strategy", "mode"]):
        piv = g.groupby("fraction")[["LCC_n0", "Eglob"]]
        mean = piv.mean(); sd = piv.std().fillna(0); p05 = piv.quantile(0.05); p95 = piv.quantile(0.95)
        for f in mean.index:
            rows.append({"strategy": strat, "mode": mode, "fraction": f,
                         "LCC_mean": mean.loc[f, "LCC_n0"], "LCC_sd": sd.loc[f, "LCC_n0"],
                         "LCC_p05": p05.loc[f, "LCC_n0"], "LCC_p95": p95.loc[f, "LCC_n0"],
                         "E_mean": mean.loc[f, "Eglob"], "E_sd": sd.loc[f, "Eglob"],
                         "E_p05": p05.loc[f, "Eglob"], "E_p95": p95.loc[f, "Eglob"]})
    return pd.DataFrame(rows)

SUM = summarize(RES); SUM_R = summarize(RES_R)

def crit_fraction(s, col="LCC_mean", thr=0.5):
    below = s[s[col] < thr]
    return float(below.fraction.min()) if len(below) else np.nan

def r_index(s, col):  # trung bình theo các mốc 0–50% (diện tích chuẩn hóa dưới đường cong)
    return float(s[col].mean())

def table_b12(SUMx, TIMESx, E0):
    marks = [0.0, 0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    out = []
    for (strat, mode), s in SUMx.groupby(["strategy", "mode"], sort=False):
        s = s.set_index(s.fraction.round(2))
        row = {"Chiến lược": strat, "Chế độ": mode}
        for m in marks:
            row[f"LCC/n0 @{int(m*100)}%"] = s.loc[m, "LCC_mean"]
        for m in [0.05, 0.10, 0.20, 0.50]:
            row[f"Eglob/E0 @{int(m*100)}%"] = s.loc[m, "E_mean"] / E0
        row["R (TB LCC/n0, 0–50%)"] = r_index(s, "LCC_mean")
        row["R_E (TB Eglob/E0, 0–50%)"] = r_index(s, "E_mean") / E0
        row["Tỷ lệ loại để LCC/n0 < 0,5"] = crit_fraction(s.reset_index(drop=True))
        row["Thời gian chạy (giây)"] = TIMESx.get((strat, mode), np.nan)
        out.append(row)
    order = {"random": 0, "degree": 1, "betweenness": 2}; morder = {"static": 0, "adaptive": 1}
    return pd.DataFrame(out).sort_values(["Chiến lược", "Chế độ"], key=lambda c: c.map(order) if c.name == "Chiến lược" else c.map(morder)).reset_index(drop=True)

E0 = SUM.loc[(SUM.fraction == 0), "E_mean"].iloc[0]
E0R = SUM_R.loc[(SUM_R.fraction == 0), "E_mean"].iloc[0]
B12 = table_b12(SUM, TIMES, E0)
B12R = table_b12(SUM_R, TIMES_R, E0R)

# Random: dải biến động tại mốc
rand = RES[RES.strategy == "random"]
rand_marks = rand[rand.fraction.isin([0.05, 0.10, 0.20, 0.50])].groupby("fraction")[["LCC_n0", "Eglob"]].agg(["mean", "std", "min", "max"])

# mốc đầu tiên mà đường tấn công nằm DƯỚI phân vị 5% của Random (vượt dải biến động)
rs = SUM[SUM.strategy == "random"].set_index("fraction")
sep = []
for (strat, mode), s_ in SUM[SUM.strategy != "random"].groupby(["strategy", "mode"]):
    s_ = s_.set_index("fraction")
    below = [f for f in s_.index if f > 0 and s_.loc[f, "LCC_mean"] < rs.loc[f, "LCC_p05"]]
    belowE = [f for f in s_.index if f > 0 and s_.loc[f, "E_mean"] < rs.loc[f, "E_p05"]]
    gap = (rs["LCC_mean"] - s_["LCC_mean"])
    sep.append({"Chiến lược": strat, "Chế độ": mode, "Mốc đầu tiên LCC < P5 Random": min(below) if below else np.nan,
                "Mốc đầu tiên Eglob < P5 Random": min(belowE) if belowE else np.nan,
                "Chênh LCC/n0 lớn nhất so với Random": gap.max(), "tại mốc": gap.idxmax()})
SEP = pd.DataFrame(sep)

# --- chồng lấp thứ tự loại bỏ (phục vụ thảo luận 6.1 và H3) ---
def jacc(a, b): a, b = set(a), set(b); return len(a & b) / len(a | b)
overlap = []
for K in [10, 20, 50, 100]:
    o = {k: v[:K] for k, v in ORDERS.items()}
    overlap.append({"K": K,
        "Degree vs Betweenness (static)": jacc(o[("degree", "static")], o[("betweenness", "static")]),
        "Static vs Adaptive (Degree)": jacc(o[("degree", "static")], o[("degree", "adaptive")]),
        "Static vs Adaptive (Betweenness)": jacc(o[("betweenness", "static")], o[("betweenness", "adaptive")]),
        "Degree adaptive vs Betweenness adaptive": jacc(o[("degree", "adaptive")], o[("betweenness", "adaptive")])})
OVERLAP = pd.DataFrame(overlap)

# đặc điểm 20 nút đầu (Betweenness static): phòng ban & tỷ lệ kết nối xuyên phòng ban
def cross_ratio(n):
    nb = list(U.neighbors(n)); return np.mean([dept[x] != dept[n] for x in nb]) if nb else np.nan
cr = {n: cross_ratio(n) for n in U.nodes()}
top_bt = ORDERS[("betweenness", "static")][:20]; top_dg = ORDERS[("degree", "static")][:20]
others = [n for n in U.nodes() if n not in set(top_bt) and U.degree(n) > 0]
TOPNODES = pd.DataFrame({"Hạng": range(1, 21),
    "Betweenness – ID": top_bt, "Betweenness – PB": [dept[n] for n in top_bt], "Betweenness – bậc": [U.degree(n) for n in top_bt],
    "Betweenness – tỷ lệ xuyên PB": [cr[n] for n in top_bt],
    "Degree – ID": top_dg, "Degree – PB": [dept[n] for n in top_dg], "Degree – bậc": [U.degree(n) for n in top_dg]})
cross_summary = {"Tỷ lệ xuyên PB – Top-20 Betweenness (TB)": float(np.nanmean([cr[n] for n in top_bt])),
                 "Tỷ lệ xuyên PB – Top-20 Degree (TB)": float(np.nanmean([cr[n] for n in top_dg])),
                 "Tỷ lệ xuyên PB – các nút còn lại (TB)": float(np.nanmean([cr[n] for n in others])),
                 "Số PB khác nhau trong Top-20 Betweenness": len(set(dept[n] for n in top_bt)),
                 "Số nút Top-20 Betweenness thuộc PB 36": sum(dept[n] == 36 for n in top_bt)}

with pd.ExcelWriter(f"{OUT}/tab/RQ3_tables.xlsx") as xw:
    B12.to_excel(xw, sheet_name="B12_OR", index=False)
    B12R.to_excel(xw, sheet_name="B12_do_nhay_hai_chieu", index=False)
    SUM.to_excel(xw, sheet_name="Duong_cong_OR", index=False)
    SUM_R.to_excel(xw, sheet_name="Duong_cong_hai_chieu", index=False)
    rand_marks.to_excel(xw, sheet_name="Random_bien_dong")
    OVERLAP.to_excel(xw, sheet_name="Chong_lap_thu_tu_loai", index=False)
    SEP.to_excel(xw, sheet_name="So_voi_dai_Random", index=False)
    TOPNODES.to_excel(xw, sheet_name="Top20_bi_loai_dau", index=False)
    pd.Series({**cross_summary, **check, "E0 (OR)": E0, "E0 (hai chiều)": E0R}).rename("Giá trị").to_frame().to_excel(xw, sheet_name="Ghi_chu")
    pd.DataFrame([{"chiến lược": k[0], "chế độ": k[1], "thứ tự loại (ID, 503 nút đầu)": " ".join(map(str, v))} for k, v in ORDERS.items()]).to_excel(xw, sheet_name="Thu_tu_loai_OR", index=False)
RES.to_csv(f"{OUT}/tab/RQ3_raw_runs_OR.csv", index=False)
RES_R.to_csv(f"{OUT}/tab/RQ3_raw_runs_RECIP.csv", index=False)
pickle.dump({"SUM": SUM, "SUM_R": SUM_R, "B12": B12, "B12R": B12R, "E0": E0, "E0R": E0R, "TIMES": TIMES,
             "OVERLAP": OVERLAP, "TOPNODES": TOPNODES, "cross": cross_summary, "check": check,
             "rand_marks": rand_marks, "SEP": SEP}, open(f"{OUT}/rq3.pkl", "wb"))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(B12.round(3).to_string()); print(); print(B12R.round(3).to_string()); print(); print(OVERLAP.round(2).to_string())
print(cross_summary); print(rand_marks.round(3)); print(SEP.round(3).to_string())
