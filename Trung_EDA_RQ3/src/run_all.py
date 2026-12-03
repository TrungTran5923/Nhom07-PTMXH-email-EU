"""Chạy lại toàn bộ phần EDA + RQ3 (khoảng 4–5 phút). Dùng: python Trung_EDA_RQ3/src/run_all.py"""
import os, subprocess, sys, time
SRC = os.path.dirname(os.path.abspath(__file__))
for step in ["step1_eda.py", "step1b_h05.py", "step2_rq3.py", "step3_rq3_fig.py"]:
    t = time.time(); print(f"== {step}", flush=True)
    subprocess.run([sys.executable, os.path.join(SRC, step)], check=True)
    print(f"   xong sau {time.time() - t:.0f} giây", flush=True)
