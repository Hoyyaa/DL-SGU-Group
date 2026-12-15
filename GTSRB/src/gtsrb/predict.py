"""Dự đoán ảnh bất kỳ (JPG/PNG) bằng một run đã huấn luyện: trả về top-k lớp và xác suất.

    python -m gtsrb.predict --run runs/e2_s43 anh1.jpg anh2.png
    python -m gtsrb.predict --run runs/e2_s43 anh.jpg --roi 5 6 24 25   # cắt theo khung trước khi resize

Ảnh nên là biển báo đã cắt sát (giống ảnh ROI của GTSRB); mô hình không tự tìm biển trong ảnh lớn.
Xử lý ảnh giống hệt lúc tạo cache (gtsrb.data.cache.load_image): RGB -> (cắt ROI) -> resize BILINEAR
-> float [0,1]. Chuẩn hóa mean/std nằm trong mô hình (nạp từ state_dict), không làm ở đây.
Dùng cho demo và báo cáo; không dùng để chấm điểm hay chọn mô hình (việc đó là của evaluate.py).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gtsrb.data.classes import CLASS_NAMES
from gtsrb.data.corruptions import blur, darken
from gtsrb.models import build_model
from gtsrb.utils.console import utf8_console


def load_model(run_dir, device="cpu"):
    """Nạp best.pt của một run. Trả về (model ở chế độ eval, cfg)."""
    # weights_only=True: chỉ nạp tensor và kiểu cơ bản, an toàn với checkpoint tải từ mạng (Hugging Face)
    ck = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=True)
    cfg = ck["cfg"]
    # mean/std tạm, không cần data/splits/norm_stats.json; giá trị thật của tập train
    # được ghi đè khi load_state_dict (norm.mean, norm.std)
    model = build_model(cfg["model"]["name"], mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


def preprocess(image, size: int = 64, roi=None) -> torch.Tensor:
    """Đường dẫn hoặc PIL.Image -> tensor (1,3,size,size) float32 trong [0,1]."""
    img = Image.open(image) if isinstance(image, (str, Path)) else image
    img = img.convert("RGB")
    if roi is not None:  # (x1,y1,x2,y2) tính cả biên, như annotation GTSRB
        x1, y1, x2, y2 = (int(v) for v in roi)
        img = img.crop((max(x1, 0), max(y1, 0), min(x2 + 1, img.width), min(y2 + 1, img.height)))
    x = np.asarray(img.resize((size, size), Image.BILINEAR))  # uint8 HWC, giống cache
    return torch.from_numpy(x.copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


@torch.no_grad()
def predict_topk(model, x: torch.Tensor, k: int = 5):
    """x: (1,3,H,W) trong [0,1]. Trả về list [(class_id, tên lớp, xác suất)] theo xác suất giảm dần."""
    device = next(model.parameters()).device
    probs = torch.softmax(model(x.to(device)), dim=1)[0].cpu()
    p, idx = probs.topk(k)
    return [(int(i), CLASS_NAMES[int(i)], float(v)) for v, i in zip(p, idx)]


def predict_image(model, image, size: int = 64, roi=None, brightness: float = 1.0, sigma: float = 0.0, k: int = 5):
    """Tiền xử lý -> (tùy chọn) làm tối/làm mờ như RQ3 -> top-k. Trả về (x, top) với x là ảnh mô hình thấy.

    brightness < 1 gọi darken(x, brightness); sigma > 0 gọi blur(x, sigma), đúng hàm dùng khi chấm độ bền.
    """
    x = preprocess(image, size, roi)
    if brightness < 1.0:
        x = darken(x, brightness)
    if sigma > 0:
        x = blur(x, sigma)
    return x, predict_topk(model, x, k)


def main(argv=None):
    utf8_console()
    ap = argparse.ArgumentParser(description="Dự đoán top-k lớp biển báo cho ảnh bất kỳ.")
    ap.add_argument("--run", required=True, help="thư mục run có best.pt, ví dụ runs/e2_s43")
    ap.add_argument("images", nargs="+", help="đường dẫn ảnh JPG/PNG")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), default=None,
                    help="khung cắt (tính cả biên) trước khi resize")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    model, cfg = load_model(a.run, a.device)
    size = cfg["data"]["img_size"]
    results = {}
    for path in a.images:
        top = predict_topk(model, preprocess(path, size, a.roi), a.k)
        results[path] = top
        print(f"\n{path}")
        for rank, (cid, name, p) in enumerate(top, 1):
            print(f"  {rank}. [{cid:2d}] {name:<45s} {p:7.2%}")
    return results


if __name__ == "__main__":
    main()
