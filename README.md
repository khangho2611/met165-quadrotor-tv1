# MET165 — Phần Thành viên 1 (TV1): CAD SolidWorks V3, Mô phỏng MuJoCo, Dataset & Baseline

> **Đề tài:** *Ứng dụng học sâu trong ước lượng lực và mô-men nhiễu cho UAV bốn cánh quạt dưới tác động của tải trọng biến đổi và nhiễu gió dựa trên mô hình 3D từ SolidWorks và mô phỏng MuJoCo.*
>
> **Học phần:** Học sâu và ứng dụng (`MET165`) — Trường Kỹ thuật HUTECH (nhóm 3 thành viên).
>
> **Phạm vi repo này:** **Chỉ chứa đúng nội dung của Thành viên 1 (TV1)** — `SolidWorks V3 → MuJoCo → Dataset (0 rò rỉ) → EDA & Z-score → Newton–Euler → Residual MLP (3 seeds) → Bàn giao cho TV2 & TV3`. Không chứa mô hình đã huấn luyện của TV2 (`GRU`, `TCN`) hay TV3 (`PI-TCN`).

---

## 1. Cấu trúc thư mục

```text
met165-quadrotor-tv1/
├── README.md                          # Tổng quan, số liệu minh chứng, hướng dẫn chạy & bàn giao
├── requirements.txt
├── CAD_V3/                            # Bản lắp SolidWorks 2025 V3 độc lập (0 giao thoa, tải chính giữa)
│   ├── assembly/Quadrotor_Frame_354.SLDASM
│   ├── parts/*.SLDPRT                 # 19 chi tiết độc lập
│   ├── params.py / sw_utils.py / run_v3.py / builders/
│   └── output/
│       ├── mass_properties.json       # Khối lượng, trọng tâm, tensor quán tính (SW & FLU)
│       ├── interference_report.json   # Kiểm tra giao thoa (interference_count = 0)
│       ├── quadrotor_cad_exported.xml # MJCF xuất từ V3 (dùng Dry.STL tách riêng tải)
│       ├── step/Quadrotor_Frame_354.STEP
│       ├── stl/                       # Dry.STL, NoProps.STL, 17_propeller_7in.STL
│       └── sw_screenshots/            # Ảnh chụp các góc chiếu SolidWorks V3
├── Code/                              # Giữ đúng cấu trúc import để chạy trực tiếp sau khi clone
│   ├── observers.py                   # Interface chung + Newton–Euler + Residual MLP (dùng cho cả TV2/TV3)
│   ├── train.py                       # Script huấn luyện Z-score train-only (dùng cho cả TV2/TV3)
│   ├── cad_solidworks/output/         # Bản đồng bộ V3 đang được MuJoCo nạp trực tiếp
│   ├── simulation/                    # config, env, controllers, trajectories, disturbances, lab_scene
│   └── deep_learning/
│       ├── generate_dataset.py        # Sinh 73 chuyến bay độc lập (seed=2026)
│       └── data/wrench_dataset_v3.npz # Dataset chính thức dùng chung (4.0 MB, SI gốc)
├── Model_v3/                          # CHỈ 3 checkpoint MLP của TV1 (seed 42, 43, 44)
│   ├── mlp.pt
│   ├── mlp_s43.pt
│   └── mlp_s44.pt
├── Output_v3/                         # Minh chứng đầu ra TV1 & phiếu bàn giao
│   ├── DATASET_CARD_V3.md
│   ├── SHA256SUMS_V3.txt
│   ├── normalization_stats_v3.npz     # Z-score (float64, chỉ tính trên tập train)
│   ├── history_mlp.csv
│   ├── train_summary_mlp.json
│   └── tv1_notebook_metrics.csv
├── Notebook/
│   └── TV1_PhanTich_V3.ipynb          # Notebook TV1 đã chạy thật (Cell 1..6; Cell 7 trống để tiếp tục)
├── ClosedLoop_Extra/                  # Thử nghiệm phụ vòng kín 140 lượt bay (ngoài dataset TV1)
│   ├── test_closed_loop_v3.py
│   ├── closed_loop_multiseed_v3.csv
│   └── closed_loop_multiseed_v3.png
└── Evidence/                          # Ảnh & GIF minh chứng (xem chú thích trong Evidence/README.md)
```

---

## 2. Minh chứng kỹ thuật từng giai đoạn

### A. Cơ khí SolidWorks V3 & Đồng bộ MuJoCo
- **Khung True-X 354 mm** (đường chéo động cơ `353.5534 mm`, cánh quạt `7 inch`).
- **Tải trọng chuẩn đặt chính giữa:** `(0, 0, -55) mm` trong hệ tọa độ Body FLU (`+X` tiến, `+Y` trái, `+Z` lên), khoảng hở gầm tải `56 mm`.
- **Kiểm tra giao thoa (`InterferenceDetectionManager`, không loại trừ chi tiết):** V1 có `15` giao thoa → **`CAD_V3` còn `0` giao thoa** (`46` instance, `19` chi tiết, `0` tham chiếu ngoài) — xem `CAD_V3/output/interference_report.json`.
- **Tách riêng hình học tránh trùng 2 hộp tải & gắn cánh quạt quay ngang:**
  - `Quadrotor_Frame_354_Dry.STL` / `Quadrotor_Frame_354_NoProps.STL` (không chứa hộp tải), hộp tải là body con `payload_attached` riêng; tắt cả `rgba` và `contype/conaffinity` khi thả tải.
  - Sửa lỗi `body_iquat` khi thay đổi khối lượng/quán tính trong `Code/simulation/env.py` và `scenarios.py` → độ lệch giữa SolidWorks V3 và MuJoCo sau biên dịch:
    - `Dry_UAV_BaseLink`: **`1.420000 kg`** (giả thiết hiệu chỉnh mật độ pin `2650 → 3563.7 kg/m³`, **không phải số cân phần cứng thực tế**).
    - `Full_Sim_Mass`: **`1.720000 kg`** | lệch trọng tâm: **`0.000093 mm`** | lệch chuẩn Frobenius tensor quán tính: **`0.000033%`**.
- *Lưu ý về `sw_urdf_exporter` v1.6.1 trên SolidWorks 2025:* khi thử xuất URDF thủ công, add-in v1.6.1 làm sai quán tính `base_link` (`0.0005072` vs `0.0079814 kg·m²`, nhỏ hơn `~15.7×`) và lệch trục `COM` so với STL — nên repo này dùng thông số đã đối chiếu trực tiếp từ `Mass Properties` + định lý trục song song.

![Môi trường phòng thử UAV 3D](Evidence/lab_scene_preview.png)

### B. Môi trường phòng thử UAV 3D (`Code/simulation/lab_scene.py`)
- Thiết kế nền tối dịu mắt: bãi đáp `H`, khung lồng an toàn, vạch độ cao `1.5 m`, cột thước đo, quạt gió công nghiệp quay theo tốc độ gió và **28 dải luồng gió** trôi theo vector `wind_w`.
- Khi thả tải, hộp tải cam rơi tự do xuống bãi `H` (chỉ là hiệu ứng hình ảnh `contype="0" conaffinity="0"`).
- **Kiểm chứng không đổi vật lý:** `python Code/simulation/lab_scene.py --verify` → `nv=6`, **`max_pos_diff = 0.000e+00 m`**, **`max_wrench_diff = 0.000e+00`**.

![Quá trình sinh 3 chuyến bay thật trong tập train](Evidence/dataset_gen_3eps.png)

### C. Dataset V3 (`Code/deep_learning/data/wrench_dataset_v3.npz`)
- **SHA-256:** `93536a761aef3387fbf84e3d43e632a0dec74d640dabbf01aa75c7daa51ff401`
- **Dung lượng:** `4,166,334` bytes (`~3.97 MB`) | **Seed:** `2026` | **Tần số:** `100 Hz` | **Cửa sổ trượt:** `L = 16` (độ phủ `0.15 s`).
- **Chống rò rỉ dữ liệu:** chia tách hoàn toàn theo chuyến bay (`episode`) → **`0` giao nhau giữa 4 tập**, **`NaN = 0`**, **`Inf = 0`**.
- **Đơn vị lưu trong `.npz`:** SI gốc (CHƯA chuẩn hóa). `Code/train.py` tự tính Z-score chỉ từ tập `train` — **không chuẩn hóa 2 lần**.

| Tập dữ liệu | Số chuyến | Số cửa sổ | Shape `X` (`float32`) | Shape `Y` (`float32`) |
|---|---:|---:|---|---|
| `train` | 45 | 26,325 | `(26325, 16, 16)` | `(26325, 6)` |
| `val` | 8 | 4,680 | `(4680, 16, 16)` | `(4680, 6)` |
| `test_indist` | 8 | 4,680 | `(4680, 16, 16)` | `(4680, 6)` |
| `test_ood` | 12 | 8,021 | `(8021, 16, 16)` | `(8021, 6)` |

- **16 đặc trưng đầu vào (`X`):** `[imu_acc(3), imu_gyro(3), R_col0(3), R_col1(3), thrust_cmd(4)]`.
- **6 nhãn đầu ra (`Y`):** `[Fx_W, Fy_W, Fz_W (N), Tx_B, Ty_B, Tz_B (N·m)]` — **tổng nhiễu tương đương** so với UAV không tải danh định (`m0 = 1.420 kg`), không phải riêng lực gió.
- **Kiểm tra chuẩn hóa Z-score (`float64`, train-only, `Output_v3/normalization_stats_v3.npz`):** `max|mean| = 6.85e-15`, `std ∈ [1.000000, 1.000000]`.

### D. Kết quả thực nghiệm TV1: `Newton–Euler` vs `Residual MLP` (3 seeds `42, 43, 44`)

Kiến trúc thực tế trong `Code/observers.py`:
- **`Newton–Euler` (`0` tham số học):** phương trình vật lý nhân quả với `m0 = 1.420 kg`, `J0`, sai phân `dω/dt` nhân quả.
- **`MLPWrenchObserver` (`201,804` tham số học):** duỗi phẳng `16 × 16 = 256` số → `Linear(256→192) + LayerNorm + SiLU` → `2` khối Residual (`Dropout = 0.1`) → đầu ra `12` số (`6` mean + `6` `log_std`). Huấn luyện GPU `cuda` (`epochs=45`, `patience=8`, `total=84.1 s`).

Số liệu thật từ `Output_v3/tv1_notebook_metrics.csv` (chạy trên `Notebook/TV1_PhanTich_V3.ipynb`):

| Tập kiểm thử | Phương pháp | Seed | `F_RMSE` (N) | `T_RMSE` (N·m) | `F_MAE` (N) | `T_MAE` (N·m) |
|---|---|---|---:|---:|---:|---:|
| `test_indist` | `Newton–Euler` | `-` | `0.07514` | `0.01007` | `0.05433` | `0.00782` |
| `test_indist` | `MLP` | `42` | `0.11772` | `0.00936` | `0.06682` | `0.00485` |
| `test_indist` | `MLP` | `43` | `0.11239` | `0.00865` | `0.05862` | `0.00427` |
| `test_indist` | `MLP` | `44` | `0.10032` | `0.00797` | `0.05818` | `0.00435` |
| `test_ood` | `Newton–Euler` | `-` | **`0.15240`** | **`0.01227`** | **`0.09578`** | **`0.00922`** |
| `test_ood` | `MLP` | `42` | `1.86470` | `0.11685` | `0.70575` | `0.04788` |
| `test_ood` | `MLP` | `43` | `1.83654` | `0.11652` | `0.70851` | `0.04751` |
| `test_ood` | `MLP` | `44` | `1.90539` | `0.12035` | `0.70235` | `0.04724` |

**Nhận xét chính:**
- Ở **`test_indist`**: `MLP` lọc nhiễu mô-men tốt hơn (`T_MAE` giảm từ `0.00782 → ~0.00449 N·m`), nhưng `Newton–Euler` vẫn thấp hơn về `F_RMSE` (`0.07514` vs `~0.11014 N`).
- Ở **`test_ood`**: `MLP` suy giảm mạnh (`F_RMSE ~ 1.869 N`, **gấp `~12.3×` `Newton–Euler`**) do không có ràng buộc vật lý — đây là động lực thực nghiệm để TV2/TV3 phát triển mô hình thời gian và **`PI-TCN`**.

![So sánh trực tuyến trong phòng thử có cục tải rơi](Evidence/compare_drop_v3.png)

### E. Thử nghiệm phụ vòng kín đa seed (`ClosedLoop_Extra/`, 140 lượt bay)
Nối ngược đầu ra ước lượng vào `GeometricSE3Controller` (`f_ff_w`, `tau_ff_b`, lọc thông thấp `α = 0.25`, kẹp `±14 N / ±1.2 N·m`) trên `10` chuyến bay ID mới (`90001..90010`) và `10` chuyến bay OOD mới (`95001..95010`), `MLP` × cả `3` seeds = `30` lượt/chế độ, **`0/140` crash**:

| Chế độ điều khiển | **ID** (`RMSE` cm, `mean±std`) | **OOD** (`RMSE` cm, `mean±std`) | Ghi chú |
|---|---:|---:|---|
| `SE3 trần` | `21.16 ± 4.21` | `39.34 ± 13.81` | Không bù nhiễu |
| `SE3 + NE (6D)` | `36.65 ± 4.68` | `44.75 ± 10.35` | Nghiêng mạnh (`69.9° / 77.0°`) do phản hồi `dω/dt` nhiễu |
| `SE3 + NE (chỉ bù F)` | `16.35 ± 2.91` | `32.94 ± 11.73` | Tắt phản hồi mô-men nhiễu → giảm ngay sai số |
| **`SE3 + MLP V3` *(3 seeds)*** | **`6.90 ± 0.79`** | `15.07 ± 8.64` | Tốt nhất ở ID; ở OOD tán rộng hơn (`max 39.31` vs `35.41 cm` của ESO) |
| `SE3 + ESO` | `8.87 ± 1.75` | `16.16 ± 7.74` | Bộ quan sát cổ điển tích hợp sẵn |

![Boxplot vòng kín đa seed](ClosedLoop_Extra/closed_loop_multiseed_v3.png)

---

## 3. Lệnh chạy lại & Bàn giao cho TV2 / TV3

```powershell
# 1. Kiểm chứng môi trường phòng thử không làm đổi vật lý
python -u Code/simulation/lab_scene.py --verify

# 2. Mở cửa sổ 3D xem trực tiếp 73 chuyến bay sinh dữ liệu (seed=2026)
python -u Code/simulation/lab_scene.py --watch-gen --speed 1.5

# 3. Mở cửa sổ 3D so sánh trực tiếp Newton–Euler vs MLP V3 (cục tải rơi + 3 mũi tên + HUD)
python -u Code/simulation/lab_scene.py --watch-observers --speed 0.8

# 4. Chạy lại thử nghiệm vòng kín 140 lượt bay
python -u ClosedLoop_Extra/test_closed_loop_v3.py
```

**Lệnh cho TV2 (GRU + Pure Causal TCN) — dùng CHUNG đúng file `wrench_dataset_v3.npz`:**
```powershell
python -u Code/train.py --dataset Code/deep_learning/data/wrench_dataset_v3.npz --models gru,tcn --seeds 42,43,44 --epochs 45 --out-dir Model_v3 --history-path Output_v3/history_tv2.csv --summary-path Output_v3/train_summary_tv2.json
```

**Lệnh cho TV3 (PI-TCN + Heteroscedastic UQ):**
```powershell
python -u Code/train.py --dataset Code/deep_learning/data/wrench_dataset_v3.npz --models pi_tcn --seeds 42,43,44 --epochs 45 --out-dir Model_v3 --history-path Output_v3/history_tv3.csv --summary-path Output_v3/train_summary_tv3.json
```

---

## 4. Hạn chế & giả thiết trung thực

- Khối lượng khô **`1.420 kg`** là giá trị hiệu chỉnh mật độ pin trong SolidWorks, **chưa phải số cân phần cứng thực tế**.
- Các ca `test_ood` có độ lệch `|X| = 40..55 mm` vượt nhẹ khe hở cơ khí danh định `±42 mm` của `CAD_V3` → được xem là **ca thử ứng suất giả lập** (synthetic stress test).
- Trong `generate_dataset.py`, hai bộ lái sinh dữ liệu (`SE3+ESO`) có đọc vận tốc sạch `state["vel"]` từ MuJoCo để giữ ổn định; **16 đặc trưng đầu vào của AI không dùng `vel` này**.
- Chưa vẽ ốc vít M3, dây điện, nắp bịt ống càng, chốt servo thả cơ khí; chưa thử in 3D, FEA bền hay bay thật.
- Cảnh phòng thử `lab_scene.py` và cục tải rơi là hình ảnh trang trí (`contype="0" conaffinity="0"`).
- `Notebook/TV1_PhanTich_V3.ipynb` giữ nguyên đầu ra đã chạy trên máy tác giả (Cell 1 dùng đường dẫn tuyệt đối cục bộ — đổi `ROOT = Path.cwd().parent` khi chạy trên máy khác; Cell 7 đang để trống).

## 5. Tài liệu tham khảo chính (đã kiểm tra DOI)

1. T. Lee, M. Leok, N. H. McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)," *49th IEEE CDC*, pp. 5420–5425, 2010. DOI: `10.1109/CDC.2010.5717652`
2. G. Dulac-Arnold et al., "Challenges of real-world reinforcement learning: definitions, benchmarks and analysis," *Machine Learning*, 2021. DOI: `10.1007/s10994-021-05961-4`
3. M. O'Connell et al., "Neural-Fly enables rapid learning for agile flight in strong winds," *Science Robotics*, Vol. 7, Issue 66, eabm6597, 2022. DOI: `10.1126/scirobotics.abm6597`
4. A. Saviolo, G. Li, G. Loianno, "Physics-Inspired Temporal Learning of Quadrotor Dynamics for Accurate Model Predictive Trajectory Tracking," *IEEE Robotics and Automation Letters*, 2022. DOI: `10.1109/LRA.2022.3192609`
5. E. Kaufmann et al., "Champion-level drone racing using deep reinforcement learning," *Nature*, Vol. 620, pp. 982–987, 2023. DOI: `10.1038/s41586-023-06419-4`
