"""
eu_core.py – Công cụ dùng chung cho phần của Trung (EDA + RQ3) – Nhóm 07, PTMXH UEH.
Dữ liệu: email-Eu-core (Stanford SNAP). Quy ước (đề xuất cho B06):
  - Đồ thị gốc: có hướng, loại self-loop, gộp cạnh trùng.
  - Phép chiếu vô hướng "OR": có cạnh {u,v} nếu u→v hoặc v→u  (dùng cho RQ3 và các chỉ số vô hướng).
  - Phép chiếu "RECIP" (hai chiều): chỉ giữ {u,v} nếu có cả u→v và v→u (kiểm tra độ nhạy).
  - Tập nút: giữ đủ 1.005 nút (kể cả nút cô lập) để mọi RQ dùng cùng tập nút; n0 = 1.005.
"""
import gzip, time, math
import numpy as np, pandas as pd, networkx as nx, igraph as ig

N0_DEFAULT = None  # gán sau khi nạp


# ------------------------------------------------------------------ nạp dữ liệu
def load_raw(edge_path, label_path):
    with gzip.open(edge_path, "rt") as f:
        E = pd.read_csv(f, sep=r"\s+", header=None, names=["source", "target"])
    with gzip.open(label_path, "rt") as f:
        L = pd.read_csv(f, sep=r"\s+", header=None, names=["node_id", "department_id"])
    return E, L


def audit_edges(E, L):
    """Kiểm tra chất lượng dữ liệu (ghi vào log QA T04)."""
    nodes_in_edges = set(E.source) | set(E.target)
    return {
        "Số dòng cạnh": len(E),
        "Self-loop": int((E.source == E.target).sum()),
        "Cạnh có hướng trùng lặp": int(E.duplicated().sum()),
        "Số nút xuất hiện trong cạnh": len(nodes_in_edges),
        "Số nút có nhãn": L.node_id.nunique(),
        "Nút có nhãn nhưng không có cạnh nào": len(set(L.node_id) - nodes_in_edges),
        "Nút có cạnh nhưng không có nhãn": len(nodes_in_edges - set(L.node_id)),
        "ID nhỏ nhất / lớn nhất": f"{L.node_id.min()} / {L.node_id.max()}",
        "Số phòng ban": L.department_id.nunique(),
    }


def build_graphs(E, L):
    """Trả về (D có hướng không self-loop, U_or, U_recip, dept dict) – cùng tập 1.005 nút."""
    nodes = sorted(L.node_id)
    D = nx.DiGraph(); D.add_nodes_from(nodes)
    D.add_edges_from((u, v) for u, v in zip(E.source, E.target) if u != v)
    U_or = D.to_undirected(reciprocal=False)
    U_rc = D.to_undirected(reciprocal=True)
    for G in (D, U_or, U_rc):
        G.remove_edges_from(nx.selfloop_edges(G))
    dept = dict(zip(L.node_id, L.department_id))
    nx.set_node_attributes(D, dept, "department"); nx.set_node_attributes(U_or, dept, "department")
    nx.set_node_attributes(U_rc, dept, "department")
    return D, U_or, U_rc, dept


# ------------------------------------------------------------------ thống kê mạng
def diameter_and_effdiam(U):
    """Đường kính và đường kính hiệu dụng 90% trên thành phần liên thông lớn nhất (đường đi chính xác)."""
    gcc = U.subgraph(max(nx.connected_components(U), key=len))
    g = ig.Graph.from_networkx(gcc)
    dist = np.array(g.distances(), dtype=float)
    iu = np.triu_indices_from(dist, k=1)
    d = dist[iu]
    d = d[np.isfinite(d)]
    return int(d.max()), float(np.percentile(d, 90)), float(d.mean())


def network_stats(D, U_or, U_rc, dept):
    rows = {}
    n = D.number_of_nodes()
    wcc = max(nx.weakly_connected_components(D), key=len)
    scc = max(nx.strongly_connected_components(D), key=len)
    diam, eff90, avgL = diameter_and_effdiam(U_or)
    rec = sum(1 for u, v in D.edges() if D.has_edge(v, u)) / D.number_of_edges()
    rows["Có hướng (gốc)"] = {
        "Số nút": n, "Số cạnh": D.number_of_edges(),
        "Mật độ": nx.density(D),
        "Bậc vào TB (= bậc ra TB)": D.number_of_edges() / n,
        "Bậc vào lớn nhất": max(d for _, d in D.in_degree()),
        "Bậc ra lớn nhất": max(d for _, d in D.out_degree()),
        "Tỷ lệ cạnh có chiều ngược lại (reciprocity)": rec,
        "Số thành phần liên thông yếu": nx.number_weakly_connected_components(D),
        "Nút trong TPLT yếu lớn nhất": len(wcc),
        "Số thành phần liên thông mạnh": nx.number_strongly_connected_components(D),
        "Nút trong TPLT mạnh lớn nhất": len(scc),
        "Nút cô lập (bậc 0)": sum(1 for _, d in D.degree() if d == 0),
        "Assortativity theo bậc (out→in)": nx.degree_assortativity_coefficient(D, x="out", y="in"),
        "Assortativity theo phòng ban": nx.attribute_assortativity_coefficient(D, "department"),
    }
    for name, U in [("Vô hướng – chiếu OR", U_or), ("Vô hướng – chiếu hai chiều", U_rc)]:
        comps = sorted(nx.connected_components(U), key=len, reverse=True)
        degs = np.array([d for _, d in U.degree()])
        r = {
            "Số nút": U.number_of_nodes(), "Số cạnh": U.number_of_edges(),
            "Mật độ": nx.density(U), "Bậc TB": degs.mean(), "Bậc lớn nhất": int(degs.max()),
            "Số thành phần liên thông": len(comps), "Nút trong TPLT lớn nhất": len(comps[0]),
            "Nút cô lập (bậc 0)": int((degs == 0).sum()),
            "Hệ số phân cụm TB": nx.average_clustering(U),
            "Hệ số phân cụm toàn cục (transitivity)": nx.transitivity(U),
            "Số tam giác": sum(nx.triangles(U).values()) // 3,
            "Assortativity theo bậc": nx.degree_assortativity_coefficient(U),
            "Assortativity theo phòng ban": nx.attribute_assortativity_coefficient(U, "department"),
        }
        if U is U_or:
            r["Đường kính (TPLT lớn nhất)"] = diam
            r["Đường kính hiệu dụng 90%"] = eff90
            r["Độ dài đường đi ngắn nhất TB"] = avgL
        rows[name] = r
    return rows


# ------------------------------------------------------------------ RQ3: độ bền
def _to_ig(U):
    """igraph với thuộc tính 'nid' = ID nút gốc; thứ tự đỉnh theo ID tăng dần."""
    nodes = sorted(U.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in U.edges()], directed=False)
    g.vs["nid"] = nodes
    return g


def lcc_size(g):
    if g.vcount() == 0: return 0
    return max(g.connected_components().sizes())


def global_efficiency(g, n0):
    """E_glob với mẫu số cố định n0(n0-1); cặp không nối được: 1/d = 0."""
    n = g.vcount()
    if n < 2: return 0.0
    d = np.array(g.distances(), dtype=float)
    np.fill_diagonal(d, np.inf)
    with np.errstate(divide="ignore"):
        inv = np.where(np.isfinite(d), 1.0 / d, 0.0)
    return inv.sum() / (n0 * (n0 - 1))


def _rank(scores, nids):
    """Sắp xếp giảm dần theo điểm; hòa thì ID nút nhỏ hơn trước (quy tắc phá hòa cố định)."""
    order = sorted(range(len(nids)), key=lambda i: (-scores[i], nids[i]))
    return [nids[i] for i in order]


def removal_order(g, strategy, seed=None):
    nids = g.vs["nid"]
    if strategy == "random":
        rng = np.random.default_rng(seed)
        return list(rng.permutation(nids))
    if strategy == "degree":
        return _rank(g.degree(), nids)
    if strategy == "betweenness":
        return _rank(g.betweenness(directed=False), nids)
    raise ValueError(strategy)


def simulate(U, strategy, mode="static", fractions=None, seed=None, n0=None, measure_eff=True):
    """Loại bỏ nút theo chiến lược; trả về DataFrame theo các mốc tỷ lệ.
    mode='static': xếp hạng 1 lần trên mạng gốc; 'adaptive': xếp hạng lại sau MỖI nút bị loại."""
    g0 = _to_ig(U)
    n0 = n0 or g0.vcount()
    fractions = fractions if fractions is not None else np.round(np.arange(0, 0.501, 0.01), 2)
    targets = sorted(set(int(round(f * n0)) for f in fractions))
    g = g0.copy()
    removed = []
    t0 = time.perf_counter()
    if mode == "static" or strategy == "random":
        order = removal_order(g0, strategy, seed)
    out = []
    k_done = 0
    for k in targets:
        while k_done < k:
            if mode == "adaptive" and strategy != "random":
                nxt = removal_order(g, strategy)[0]
            else:
                nxt = order[k_done]
            vid = g.vs.find(nid=nxt).index
            g.delete_vertices(vid); removed.append(nxt); k_done += 1
        out.append({"k_removed": k, "fraction": k / n0, "LCC_n0": lcc_size(g) / n0,
                    "Eglob": global_efficiency(g, n0) if measure_eff else np.nan})
    df = pd.DataFrame(out)
    df["strategy"], df["mode"], df["seed"] = strategy, mode, seed
    df.attrs["seconds"] = time.perf_counter() - t0
    df.attrs["removed"] = removed
    return df


def robustness_R(df):
    """Chỉ số R (Schneider và cộng sự, 2011): trung bình LCC/n0 trên các mốc (≈ diện tích dưới đường cong)."""
    return float(df["LCC_n0"].mean())
