# Minh chứng hình ảnh & hoạt ảnh — TV1 (CAD V3 · MuJoCo)

> **Lưu ý trung thực:** Toàn bộ cảnh phòng thử trong nhà (bãi `H`, quạt gió công nghiệp, 28 dải luồng gió, cục tải rơi xuống sàn) đều là lớp **trang trí thuần hình ảnh** (`contype="0" conaffinity="0"`). Kết quả kiểm chứng `python Code/simulation/lab_scene.py --verify` cho **`max_pos_diff = 0.000e+00 m`**, **`max_wrench_diff = 0.000e+00`** so với môi trường vật lý gốc `QuadrotorCADEnv`.

| Tệp minh chứng | Nội dung chứng minh |
|---|---|
| `lab_scene_preview.png` / `.gif` | Phòng thử UAV 3D nền tối: bãi `H`, vạch độ cao `1.5 m`, cánh quạt drone quay ngang CW/CCW, cánh quạt công nghiệp quay theo tốc độ gió và 28 dải luồng gió chảy theo `wind_w`. |
| `dataset_gen_3eps.png` | 3 chuyến bay đầu thật trong tập `train` (`seed=2026`): `ep00` (`figure8`, `SE3+ESO`, `64 g`), `ep01` (`helix`, `SE3`, `161 g`, thả tại `3.50 s`), `ep02` (`hover`, `SE3+ESO`, `218 g`) kèm đồ thị nhãn `Fx/Fz` ghi được (`585` cửa sổ/chuyến). |
| `compare_drop_v3.png` / `.gif` | Chạy trực tuyến song song `Newton–Euler` (mũi tên **xanh ngọc**) và `MLP V3 seed 42` (mũi tên **cam**) so với lực thật `TRUE` (mũi tên **trắng**) trên chuyến bay mới `seed=99999`. Cục tải cam thả ở `2.50 s` rơi tự do xuống chạm bãi `H`. |
| `closed_loop_compare_v3.png` | Thử nghiệm vòng kín phụ (1 seed ID `99999` + 1 seed OOD `77777`) nối ngược đầu ra ước lượng vào `GeometricSE3Controller` (`SE3 trần`, `SE3+NE`, `SE3+MLP V3`, `SE3+ESO`). |
| `closed_loop_multiseed_v3.png` | Thử nghiệm vòng kín đa seed (**140 lượt bay**: `10` chuyến ID mới + `10` chuyến OOD mới, `MLP` × `3` training seeds `42, 43, 44`, `0/140` crash). Có thêm nhánh `SE3+NE (chỉ bù F)` để chứng minh nguyên nhân `NE (6D)` rung mạnh là do phản hồi mô-men `dω/dt` nhiễu. |
