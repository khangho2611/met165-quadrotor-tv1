# DATASET CARD — `wrench_dataset_v3.npz` (Bàn giao TV1 → TV2 & TV3)

- **Đề tài:** Ứng dụng học sâu trong ước lượng lực và mô-men nhiễu cho UAV bốn cánh quạt dưới tác động của tải trọng biến đổi và nhiễu gió dựa trên mô hình 3D từ SolidWorks và mô phỏng MuJoCo.
- **Phiên bản CAD:** `CAD_V3` (`0` giao thoa, tải chuẩn chính giữa `(0, 0, -55) mm`, tách riêng `Quadrotor_Frame_354_Dry.STL` và `Quadrotor_Frame_354_NoProps.STL`, sai lệch SW↔MuJoCo `0.000033%`).
- **File dataset:** `Code/deep_learning/data/wrench_dataset_v3.npz` (`4,166,334` bytes)
- **SHA-256:** `93536a761aef3387fbf84e3d43e632a0dec74d640dabbf01aa75c7daa51ff401`
- **Seed sinh dữ liệu:** `2026`
- **Đơn vị lưu trong `.npz`:** SI gốc (CHƯA chuẩn hóa). `Code/train.py` tự tính Z-score từ tập `train` — **không chuẩn hóa 2 lần**.
- **Thống kê Z-score tham chiếu (`float64`, train-only):** `Output_v3/normalization_stats_v3.npz`.

## 1. Quy mô & kiểm tra toàn vẹn
- `NaN = 0`, `Inf = 0`, giao nhau chuyến bay giữa 4 tập = **`0`**.

| Tập | Số chuyến | Số cửa sổ | `X` shape (`float32`) | `Y` shape (`float32`) |
|---|---:|---:|---|---|
| `train` | 45 | 26,325 | `(26325, 16, 16)` | `(26325, 6)` |
| `val` | 8 | 4,680 | `(4680, 16, 16)` | `(4680, 6)` |
| `test_indist` | 8 | 4,680 | `(4680, 16, 16)` | `(4680, 6)` |
| `test_ood` | 12 | 8,021 | `(8021, 16, 16)` | `(8021, 6)` |

## 2. Giao diện dữ liệu (100 Hz, cửa sổ `L = 16`, độ phủ `0.15 s`)
- **Keys:** `<split>_X`, `<split>_Y`, `<split>_ep`, `<split>_innov` (`<split> ∈ {train, val, test_indist, test_ood}`).
- **16 đầu vào (`X`):** `[imu_acc(3), imu_gyro(3), R_col0(3), R_col1(3), thrust_cmd(4)]`.
- **6 nhãn đầu ra (`Y`):** `[Fx_W, Fy_W, Fz_W (N), Tx_B, Ty_B, Tz_B (N·m)]` — tổng nhiễu tương đương quanh UAV danh định khô (`m0 = 1.420 kg`).

## 3. Kết quả mốc TV1 (từ `Output_v3/tv1_notebook_metrics.csv`)
| Tập | Phương pháp | Force RMSE (N) | Torque RMSE (N·m) |
|---|---|---:|---:|
| `test_indist` | Newton–Euler (`0` params) | 0.07514 | 0.01007 |
| `test_indist` | MLP (3 seeds `42,43,44`, `201,804` params) | 0.11014 ± 0.00728 | 0.00866 ± 0.00057 |
| `test_ood` | Newton–Euler (`0` params) | 0.15240 | 0.01227 |
| `test_ood` | MLP (3 seeds `42,43,44`, `201,804` params) | 1.86888 ± 0.02826 | 0.11791 ± 0.00173 |

*(Bổ sung ngoài dataset: thử nghiệm vòng kín 140 lượt bay trong `THANHVIEN1/closed_loop_multiseed_v3.csv` — ở ID: `SE3 trần` `21.16±4.21 cm`, `SE3+NE(6D)` `36.65±4.68 cm`, `SE3+NE(chỉ F)` `16.35±2.91 cm`, `SE3+MLP(3s)` **`6.90±0.79 cm`**, `SE3+ESO` `8.87±1.75 cm`; ở OOD: `SE3+MLP(3s)` `15.07±8.64 cm` vs `SE3+ESO` `16.16±7.74 cm`.)*

## 4. Lệnh chạy ngay cho TV2 & TV3 (dùng CHUNG file `wrench_dataset_v3.npz` này)
**TV2 (GRU + Pure Causal TCN):**
```powershell
python -u Code/train.py --dataset Code/deep_learning/data/wrench_dataset_v3.npz --models gru,tcn --seeds 42,43,44 --epochs 45 --out-dir Model_v3 --history-path Output_v3/history_tv2.csv --summary-path Output_v3/train_summary_tv2.json
```
**TV3 (PI-TCN + Heteroscedastic UQ):**
```powershell
python -u Code/train.py --dataset Code/deep_learning/data/wrench_dataset_v3.npz --models pi_tcn --seeds 42,43,44 --epochs 45 --out-dir Model_v3 --history-path Output_v3/history_tv3.csv --summary-path Output_v3/train_summary_tv3.json
```

## 5. Giới hạn cần ghi rõ khi viết báo cáo
- Khối lượng khô `1.420 kg` là giá trị hiệu chỉnh mật độ pin trong SolidWorks, chưa phải số cân thực tế.
- `test_ood` có độ lệch `|X| = 40..55 mm` vượt nhẹ biên cơ khí danh định `±42 mm` của `CAD_V3` → xem như ca thử ứng suất giả lập.
- Cảnh phòng thử `Code/simulation/lab_scene.py` và cục tải rơi chỉ để minh họa hình ảnh (`contype="0"`), không làm thay đổi dữ liệu.
- Chưa vẽ ốc vít M3, dây điện, nắp càng, chốt servo thả cơ khí; chưa thử in 3D, FEA hay bay thật.
