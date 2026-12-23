# Nhóm 07 – Phân tích mạng xã hội (UEH)

**Đề tài:** Cấu trúc phòng ban, nút cầu nối và độ bền của mạng email nội bộ tổ chức – bộ dữ liệu email-Eu-core (Stanford SNAP).

| Câu hỏi | Nội dung | Phụ trách | Thư mục |
|---|---|---|---|
| EDA | Đối chiếu SNAP, thống kê mạng, phân bố bậc, phòng ban, trực quan hóa | Trung | [`Trung_EDA_RQ3/`](Trung_EDA_RQ3/) |
| RQ1 | Phát hiện cộng đồng so với phòng ban | Duy Hiếu | kết quả gốc: [`data/rq1_results/`](data/rq1_results/); bảng, hình theo outline: [`Tong_hop_Chuong3-7/`](Tong_hop_Chuong3-7/) |
| RQ2 | Nút cầu nối (Betweenness, Participation, Constraint…) | Anh Cường (bản chạy của Trung để đối chiếu) | [`Tong_hop_Chuong3-7/`](Tong_hop_Chuong3-7/) |
| RQ3 | Độ bền mạng khi loại bỏ nút | Trung | [`Trung_EDA_RQ3/`](Trung_EDA_RQ3/) |
| Tổng hợp | Viết paper, tổng hợp lý thuyết | Chị Phượng | bản ghép chương 3–7: [`Tong_hop_Chuong3-7/report/`](Tong_hop_Chuong3-7/report/) |

Dữ liệu dùng chung nằm ở [`data/`](data/). Mỗi thành viên dùng một thư mục riêng để tránh ghi đè lên nhau.

## Quy ước đồ thị (B06 – đã dùng thống nhất ở EDA, RQ1, RQ2, RQ3)
- Loại 642 self-loop khỏi mọi chỉ số; giữ đủ 1.005 nút.
- Đồ thị có hướng làm gốc; phép chiếu vô hướng chính là **OR** (u→v hoặc v→u, 16.064 cạnh); phép chiếu **hai chiều** (8.865 cạnh) để kiểm tra độ nhạy.
- LCC = thành phần liên thông lớn nhất của đồ thị vô hướng (tương đương TPLT yếu).
- Phá hòa theo ID nút tăng dần.

## Chạy lại toàn bộ trên Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TrungTran5923/Nhom07-PTMXH-email-EU/blob/main/Nhom07_email_EU_Chuong3-7.ipynb)

Notebook `Nhom07_email_EU_Chuong3-7.ipynb` tự lấy repo, chạy EDA, RQ1, RQ2, RQ3, tích hợp và hiện toàn bộ bảng, hình của chương 3–7 (khoảng 6–10 phút). Mở bằng File → Save a copy in Drive rồi Runtime → Run all.

## Cài đặt nhanh
```bash
pip install -r requirements.txt
python Trung_EDA_RQ3/src/run_all.py          # EDA + RQ3, khoảng 5 phút
python Tong_hop_Chuong3-7/src/rq1_figs.py    # B09, B10, H07–H10 từ kết quả RQ1
python Tong_hop_Chuong3-7/src/rq2.py         # RQ2: B11, H11–H14
python Tong_hop_Chuong3-7/src/extra_figs.py  # H02, H05, H18
```
