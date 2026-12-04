"""Làm tối và làm mờ ảnh để CHẤM ĐIỂM độ bền của mô hình (RQ3).

Khác augmentation lúc train (dataset.py, ngẫu nhiên, có xác suất): ở đây mỗi điều kiện có một mức cố định,
áp lên mọi ảnh test như nhau, để mọi thí nghiệm E1–E6 được chấm trên cùng một bộ ảnh.
Ảnh vào và ra đều là float32 trong [0,1], chưa chuẩn hóa (chuẩn hóa nằm trong mô hình).
"""
import math

import torch
from torchvision.transforms.v2 import functional as F

# Các mức đã chốt trước khi chạy thí nghiệm. Không đổi sau khi thấy kết quả.
CONDITIONS = {"orig": ["-"], "dark": [0.70, 0.55, 0.35], "blur": [1.0, 1.5, 2.5]}


def darken(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Giảm độ sáng: x * factor (factor 0.35 = còn 35% độ sáng)."""
    return (x * factor).clamp(0.0, 1.0)


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur, kernel 2*ceil(3*sigma)+1 (phủ ±3 sigma), giữ nguyên shape."""
    k = 2 * math.ceil(3 * sigma) + 1
    return F.gaussian_blur(x, kernel_size=[k, k], sigma=[sigma, sigma]).clamp(0.0, 1.0)


def apply_condition(x: torch.Tensor, condition: str, level) -> torch.Tensor:
    """condition trong CONDITIONS; level là số hoặc chuỗi ("0.70"); "orig" trả lại x nguyên."""
    if condition == "orig":
        return x
    if condition == "dark":
        return darken(x, float(level))
    if condition == "blur":
        return blur(x, float(level))
    raise ValueError(f"Không có điều kiện '{condition}'. Hiện có: {list(CONDITIONS)}")


def level_str(condition: str, level) -> str:
    """Chuỗi mức ghi vào CSV: '-', '0.70', '0.55', '0.35', '1.0', '1.5', '2.5'."""
    if condition == "orig":
        return "-"
    return f"{float(level):.2f}" if condition == "dark" else f"{float(level):.1f}"
