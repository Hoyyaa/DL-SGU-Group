# Câu hỏi nghiên cứu và tiêu chí kết luận (chốt TRƯỚC khi chấm test)

File này cố định cách trả lời từng RQ **trước khi** ai trong nhóm chạy `gtsrb.evaluate` trên tập test.
Sau khi đã thấy điểm test thì không sửa ngưỡng, độ đo hay cặp so sánh ở đây. Nếu buộc phải sửa,
giữ nguyên bản cũ, ghi thêm mục "Thay đổi sau khi chấm test" ở cuối file, nêu lý do, và báo cáo cả hai kết quả.

Lúc soạn file này nhóm đã thấy điểm **val** của 18 run (E1–E6 × 3 seed), chưa thấy điểm test.

## 1. Dữ liệu và run dùng để kết luận

- Tập test chính thức GTSRB: 12.630 ảnh, cache `data/processed/gtsrb64_test.npz`. Chỉ đọc trong `gtsrb.evaluate`.
- Mỗi thí nghiệm 3 seed: 42, 43, 44. Dùng `best.pt` (chọn theo Macro-F1 val), tất cả run có `git_dirty=false`,
  `fast=false`, code huấn luyện giống tag `exp-v1`.
- Điều kiện chấm (`gtsrb.data.corruptions.CONDITIONS`): ảnh gốc; tối ×0,70 / ×0,55 / ×0,35; mờ Gauss σ 1,0 / 1,5 / 2,5.

## 2. Độ đo

| Tên | Định nghĩa |
| --- | --- |
| `orig` | Macro-F1 test trên ảnh gốc |
| `dark` | trung bình Macro-F1 test trên 3 mức tối |
| `blur` | trung bình Macro-F1 test trên 3 mức mờ |

Dùng trung bình 3 mức thay vì chọn một mức, để không phải chọn mức "đẹp" sau khi thấy kết quả.
Điểm từng mức vẫn được báo cáo đầy đủ (bảng và biểu đồ), nhưng không dùng để kết luận.

## 3. Quy tắc kết luận

Mỗi so sánh có dạng "A tốt hơn B" (A là mô hình mà giả thuyết cho là tốt hơn).
`Δ` = trung bình 3 seed của A − trung bình 3 seed của B, tính trên một độ đo ở mục 2.

**Ủng hộ giả thuyết** khi đủ cả ba điều kiện:

1. **Ổn định theo seed:** Δ của từng cặp seed (42–42, 43–43, 44–44) cùng dấu với Δ.
2. **Có ý nghĩa thống kê:** khoảng tin cậy 95% của Δ theo bootstrap ghép cặp trên ảnh test không chứa 0.
   Mỗi vòng lấy lại 12.630 ảnh có hoàn lại; cùng một mẫu ảnh dùng cho cả 6 mô hình (3 seed × 2 thí nghiệm);
   2.000 vòng, seed bootstrap 0, khoảng phân vị 2,5–97,5.
3. **Đủ lớn để có ý nghĩa thực tế:** |Δ| ≥ **0,005** (0,5 điểm Macro-F1).
   Lấy khoảng 2 lần độ lệch chuẩn theo seed của Macro-F1 val ở E2 (0,0024). Độ lệch chuẩn val của các thí nghiệm
   khác nằm trong khoảng 0,0007–0,0052, nên chênh dưới 0,005 coi như nằm trong dao động do seed.

**Ngược giả thuyết:** đủ ba điều kiện nhưng Δ < 0. **Chưa đủ chứng cứ:** thiếu bất kỳ điều kiện nào.
"Chưa đủ chứng cứ" là một kết luận hợp lệ, được báo cáo như các kết luận khác.

Điều kiện 2 không đổi theo số so sánh (không hiệu chỉnh Bonferroni); điều kiện 1 và 3 đã làm quy tắc chặt hơn.
Báo cáo ghi rõ có 6 so sánh chính.

Cài đặt: `python -m gtsrb.compare` (`src/gtsrb/compare.py`, hằng `MIN_DELTA`, `N_BOOT`, `BOOT_SEED`),
đọc `results/eval/preds/*.npz` do `gtsrb.evaluate` ghi, ra `results/rq_compare.csv`.

## 4. Các câu hỏi

| RQ | Giả thuyết | So sánh (A vs B) | Độ đo | Vai trò |
| --- | --- | --- | --- | --- |
| RQ1 | ResNet-18 cho Macro-F1 cao hơn CNN nhỏ | E2 vs E1 | `orig` | chính |
| RQ2 | Bỏ skip connection làm giảm Macro-F1 của mạng 18 lớp | E2 vs E6 | `orig` | chính |
| RQ3a | Aug độ sáng giúp mô hình bền hơn với ảnh tối | E2 vs E3 | `dark` | chính |
| RQ3b | Aug làm mờ giúp mô hình bền hơn với ảnh mờ | E2 vs E4 | `blur` | chính |
| RQ3c | Aug quang học (sáng + mờ) giúp hơn chỉ aug hình học | E2 vs E5 | `dark` và `blur` | chính (2 so sánh) |
| RQ3a/b/c | Aug có làm giảm điểm ảnh gốc không | E2 vs E3, E4, E5 | `orig` | phụ, chỉ thảo luận |

Phần mô tả thêm, không dùng quy tắc ở mục 3:

- **RQ1:** số tham số và latency (ms/ảnh, batch 1, cùng một máy) từ `results/efficiency.csv`; nêu đánh đổi chi phí.
- **RQ2:** đường cong val theo epoch (E6 khởi đầu chậm hơn: val Macro-F1 epoch 1 khoảng 0,44–0,78 so với
  0,86–0,96 của E2), epoch đạt tốt nhất, và chuẩn gradient theo độ sâu (`results/gradflow_s42.csv`, W&B `grad_norm/*`).
  Nếu điểm test cuối không khác nhau, kết luận RQ2 tách rõ hai ý: "điểm cuối" (theo mục 3) và "tốc độ / độ ổn định
  khi huấn luyện" (mô tả).
- **RQ3:** điểm từng mức tối / mờ (biểu đồ Macro-F1 theo mức), ma trận nhầm lẫn ở mức nặng nhất.

## 5. Hạn chế đã biết (ghi vào báo cáo)

- **Khác phần cứng khi huấn luyện:** E1, E2, E3 chạy trên GTX 1650 (máy A); E4, E5, E6 chạy trên Tesla T4 (Colab),
  Python 3.13, CUDA 13.0. Cùng code, cùng seed nhưng khác GPU / phiên bản thư viện thì kết quả không giống hệt nhau.
  Vì vậy RQ2, RQ3b, RQ3c (E2 so với run trên T4) lẫn thêm ảnh hưởng phần cứng; RQ1 và RQ3a cùng phần cứng.
  Có thể kiểm tra bằng một run `e2_s42` trên T4 (`runs_hwcheck/`, notebook Colab, `EXP = "e2"`): chỉ dùng để ước lượng
  độ lớn ảnh hưởng này, không thay E2 gốc trong các so sánh.
- Thời gian huấn luyện không so sánh được giữa hai loại GPU; chỉ so latency đo lại trên cùng một máy lúc chấm.
- Làm tối / mờ là biến đổi tổng hợp, không thay được ảnh tối / mờ thật.
- 3 seed là ít; điều kiện 1 (cùng dấu cả 3 cặp) bù một phần.

## 6. Duyệt

| Thành viên | Đồng ý (ngày) |
| --- | --- |
| A | |
| B | |
| C | |

Chỉ chạy `gtsrb.evaluate` trên tập test sau khi cả ba đã điền ô trên và file này đã merge vào `main`.
