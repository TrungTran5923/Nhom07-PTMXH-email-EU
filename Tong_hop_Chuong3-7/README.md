# Tổng hợp chương 3–7 (bản ghép để nhóm rà soát)

- **Báo cáo:** `report/Nhom07_Chuong3-7_email-Eu-core.docx` – chương 3–7 theo format UEH, có mục lục, danh mục bảng/hình. Chỗ tô vàng là việc còn chờ (câu chữ H1–H3 theo B01, ảnh Gephi cho H05, đối chiếu B04).
- **RQ1 (`src/rq1_figs.py`):** đọc kết quả gốc của nhóm trong `data/rq1_results/` (không chạy lại Louvain/Infomap), dựng B09, B10, H07–H10 theo outline; thêm kiểm tra Label Propagation 30 seed bằng igraph.
- **RQ2 (`src/rq2.py`):** Degree, Betweenness, Participation (Louvain seed 44, thêm theo phòng ban và Infomap), Burt’s Constraint, Articulation Points; Spearman, Jaccard Top-K, tỷ lệ xuyên phòng ban; B11, H11–H14; mô phỏng loại bỏ theo Participation và Constraint để nối với RQ3.
- **Tích hợp (`src/extra_figs.py`):** H02 (quy trình), H05 (bản xem trước Python), H18 (sơ đồ tích hợp).
- **Bảng:** `out/tab/RQ1_tables_tong_hop.xlsx`, `out/tab/RQ2_tables.xlsx`. Hình PNG 300 dpi: `out/fig/`.

Chạy `Trung_EDA_RQ3/src/run_all.py` trước (tạo `rq3.pkl` cho RQ2 và H18). Đồ thị và quy ước giống hệt các phần khác (B06).
