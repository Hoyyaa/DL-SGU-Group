# MLP – Multi-Layer Perceptron

| Notebook | Nội dung |
|---|---|
| [Func_apxm_MLP.ipynb](Func_apxm_MLP.ipynb) | Dùng MLP một lớp ẩn (sigmoid) để xấp xỉ hàm mật độ Gauss 2D. Khảo sát sai số train/test khi thay đổi **(A)** số mẫu huấn luyện, **(B)** số nút ẩn và **(C)** số epoch, có vẽ đồ thị 3D. |
| [MNIST_MLP.ipynb](MNIST_MLP.ipynb) | Phân loại chữ số viết tay MNIST bằng MLP: Flatten → 512 (ReLU) → Dropout 0.2 → 512 (ReLU) → Dropout 0.2 → 10. Có ví dụ lấy đặc trưng ở lớp ẩn `fc2` bằng forward hook. |

## Dữ liệu

- `Func_apxm_MLP`: dữ liệu tự sinh bằng `scipy.stats.multivariate_normal` trên lưới 2D.
- `MNIST_MLP`: MNIST tự tải về `./data/` khi chạy lần đầu (cần Internet).

## Thông số chính

| | Loss | Optimizer | Batch | Epoch |
|---|---|---|---|---|
| Func_apxm_MLP | `MSELoss` | SGD, lr = 0.01 | 128 | 100 (thay đổi trong thí nghiệm C) |
| MNIST_MLP | `CrossEntropyLoss` | SGD, lr = 0.01 | 128 | 30 |

## Ghi chú

- Thí nghiệm A/B/C trong `Func_apxm_MLP` huấn luyện lại model nhiều lần nên chạy khá lâu. Muốn thử nhanh thì giảm số epoch hoặc phạm vi quét.
- Đã chạy thử `MNIST_MLP` với 2 epoch trên GPU: val_acc ≈ 0.83.
