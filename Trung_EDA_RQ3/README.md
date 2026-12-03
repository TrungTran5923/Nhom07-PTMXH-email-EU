# EDA và RQ3 – Trần Lê Minh Trung

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TrungTran5923/Nhom07-PTMXH-email-EU/blob/main/Trung_EDA_RQ3/Nhom07_email_EU_EDA_RQ3_Trung.ipynb)

Phụ trách theo outline: mục 3.1 (bảng T06), 3.3, 3.6, 4 (B08, H03–H06), 5.3 (H15–H17, B12), 6 (thảo luận tích hợp), nháp 7.1.

## Kết quả chính
- **Dữ liệu khớp SNAP:** 1.005 nút, 25.571 cạnh (642 self-loop), TPLT yếu lớn nhất 986, TPLT mạnh lớn nhất 803, hệ số phân cụm 0,3994, đường kính 7.
- **Gom theo phòng ban:** 34,7% cạnh nằm trong cùng phòng ban, so với 4,7% khi xáo nhãn ngẫu nhiên (1.000 lần); assortativity theo phòng ban 0,30.
- **Độ bền (phép chiếu OR):** tỷ lệ loại làm LCC/n₀ < 0,5 là 47% với Random, 33% với Degree, 30% với Betweenness và 25% với Betweenness Adaptive.
- **Hiệu quả toàn mạng giảm sớm hơn phân mảnh:** loại 10% nút theo Betweenness còn 56% hiệu quả ban đầu, so với 79% khi loại ngẫu nhiên.
- **Độ nhạy:** thứ tự mức gây hại giữ nguyên trên phép chiếu hai chiều.

## Cấu trúc
| Đường dẫn | Nội dung |
|---|---|
| `Nhom07_email_EU_EDA_RQ3_Trung.ipynb` | Notebook đã chạy kèm kết quả; mở bằng Colab → Runtime → Run all (~5 phút) |
| `src/eu_core.py` | Hàm dùng chung: nạp dữ liệu, dựng đồ thị, chỉ số mạng, mô phỏng loại bỏ nút |
| `src/plot_style.py` | Quy ước hình: 300 dpi, màu cố định cho từng chiến lược |
| `src/step1_eda.py` | T06, B08, H03, H04, H06, file Gephi, baseline xáo nhãn |
| `src/step1b_h05.py` | Bản xem trước H05 (ForceAtlas2) |
| `src/step2_rq3.py` | Mô phỏng RQ3: Random ×50, Degree, Betweenness; Static và Adaptive; độ nhạy |
| `src/step3_rq3_fig.py` | H15, H16, H17, PL_H17b |
| `src/run_all.py` | Chạy lần lượt 4 bước trên |
| `out/tab/EDA_tables.xlsx` | T06, B08, nhật ký kiểm tra dữ liệu, kích thước phòng ban, ma trận trộn |
| `out/tab/RQ3_tables.xlsx` | B12, độ nhạy, đường cong đầy đủ, biến động Random, chồng lấp thứ tự loại, Top-20 |
| `out/tab/RQ3_raw_runs_*.csv` | Kết quả từng lần chạy, từng mốc |
| `out/fig/` | Hình PNG 300 dpi |
| `out/H05_email_eu_core_for_gephi.gexf` | Đầu vào Gephi cho H05 |
| `report/` | Bản viết các mục phụ trách, trình bày theo format UEH |

## Thiết lập thí nghiệm RQ3
- Mốc loại bỏ 0–50%, bước 1%; n₀ = 1.005 cố định.
- Thước đo: LCC/n₀; hiệu quả toàn mạng (Latora & Marchiori, 2001) với mẫu số n₀(n₀−1); chỉ số R (Schneider và cộng sự, 2011).
- Random: seed 0–49 (hai chiều: 0–19). Adaptive tính lại thứ hạng sau mỗi nút, không xấp xỉ.
- Betweenness của python-igraph được đối chiếu với NetworkX (sai lệch lớn nhất 3,6×10⁻¹²).

Ghi chú: loại bỏ nút là mô phỏng cấu trúc, không phải dự báo nhân sự; ID nút là ẩn danh.
