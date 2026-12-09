"""Chấm một hoặc nhiều run trên TẬP TEST, ở ảnh gốc và các mức tối / mờ (CONTRACTS mục 5).

    python -m gtsrb.evaluate --run runs/e2_s42 --conditions orig,dark,blur
    python -m gtsrb.evaluate --run runs/e2_s42 runs/e2_s43 runs/e2_s44      # nhiều run một lần

Cần cache test trước (một lần):
    python -m gtsrb.data.cache --test_dir data/raw/Test --test_csv data/raw/Test.csv

Ghi:
- results/eval/<name>_s<seed>.csv: exp, seed, condition, level, macro_f1, acc (mỗi run một file, chạy lại thì ghi đè);
- results/efficiency.csv: exp, seed, params, latency_ms (mỗi run một dòng, chạy lại thì thay dòng cũ;
  tên thiết bị đo chỉ in ra màn hình, ghi vào báo cáo / README);
- results/eval/preds/<name>_s<seed>.npz: nhãn thật "y" và nhãn dự đoán từng ảnh cho mỗi điều kiện
  (khóa "orig_-", "dark_0.70", ..., "blur_2.5"), dùng cho gtsrb.compare. Không vào Git.

Đây là file DUY NHẤT được đọc tập test, và chỉ sau khi đã gắn tag exp-v1. Dùng checkpoint best.pt
(đã chọn theo val). Không dùng kết quả ở đây để chọn lr, epoch hay mô hình.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gtsrb.data.corruptions import CONDITIONS, apply_condition, level_str
from gtsrb.models import build_model
from gtsrb.train import scores
from gtsrb.utils.config import ROOT
from gtsrb.utils.console import utf8_console

EVAL_COLS = ["exp", "seed", "condition", "level", "macro_f1", "acc"]
EFF_COLS = ["exp", "seed", "params", "latency_ms"]


def pred_key(condition: str, level: str) -> str:
    """Tên mảng trong results/eval/preds/<name>_s<seed>.npz, ví dụ "orig_-", "dark_0.35"."""
    return f"{condition}_{level}"


def require_tag(tag: str = "exp-v1") -> None:
    """Chỉ chấm test khi cấu hình thí nghiệm đã khóa bằng tag."""
    r = subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"Chưa có tag {tag} (thử git fetch --tags). Chưa được chấm tập test.")


def load_test(cfg: dict):
    """Cache test cùng cỡ ảnh / ROI với lúc train. Trả về (x uint8 NHWC, y)."""
    d = cfg["data"]
    path = ROOT / d["cache"].replace(".npz", "_test.npz")
    if not path.exists():
        raise SystemExit(f"Chưa có {path}. Tạo bằng: python -m gtsrb.data.cache "
                         "--test_dir data/raw/Test --test_csv data/raw/Test.csv")
    c = np.load(path)
    if c["x"].shape[1:3] != (d["img_size"], d["img_size"]) or bool(c["use_roi"]) != bool(d.get("use_roi", True)):
        raise ValueError(f"Cache test {path} khác img_size / use_roi của run. Tạo lại cache test.")
    return c["x"], c["y"]


def load_run(run_dir: Path, device):
    """Nạp best.pt. Từ chối run --fast; cảnh báo run git_dirty."""
    env = json.loads((run_dir / "env.json").read_text())
    if env.get("fast"):
        raise SystemExit(f"{run_dir} là run --fast (thử pipeline), không chấm làm số liệu.")
    if env.get("git_dirty"):
        print(f"CẢNH BÁO: {run_dir} có git_dirty=true, cần ghi rõ trong nhật ký và báo cáo.")
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg["model"]["name"]).to(device)
    model.load_state_dict(ck["model"])  # mean/std của train nằm trong state_dict (norm.mean, norm.std)
    return model.eval(), cfg


@torch.no_grad()
def predict(model, x_u8: np.ndarray, condition: str, level, device, batch_size: int = 256) -> np.ndarray:
    preds = []
    for i in range(0, len(x_u8), batch_size):
        x = torch.from_numpy(x_u8[i:i + batch_size]).to(device).permute(0, 3, 1, 2).float() / 255.0
        preds.append(model(apply_condition(x, condition, level)).argmax(1).cpu())
    return torch.cat(preds).numpy()


@torch.no_grad()
def latency_ms(model, device, img_size: int = 64, warmup: int = 10, runs: int = 100) -> float:
    """ms cho một ảnh (batch 1): trung bình `runs` lần sau `warmup` lần khởi động."""
    x = torch.rand(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


def evaluate_run(run_dir: Path, conditions, out_dir: Path, device, latency_runs: int = 100) -> pd.DataFrame:
    model, cfg = load_run(run_dir, device)
    x, y = load_test(cfg)
    exp, seed = cfg["name"], int(cfg["seed"])

    rows, preds = [], {"y": y.astype(np.int16)}
    for cond in conditions:
        for level in CONDITIONS[cond]:
            p = predict(model, x, cond, level, device)
            preds[pred_key(cond, level_str(cond, level))] = p.astype(np.int16)
            acc, f1 = scores(y, p)
            rows.append(dict(exp=exp, seed=seed, condition=cond, level=level_str(cond, level),
                             macro_f1=round(f1, 5), acc=round(acc, 5)))
            print(f"{run_dir.name}  {cond:5s} {level_str(cond, level):>4s}  macro_f1 {f1:.4f}  acc {acc:.4f}")
    df = pd.DataFrame(rows, columns=EVAL_COLS)
    (out_dir / "eval" / "preds").mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "eval" / f"{exp}_s{seed}.csv", index=False)
    # nhãn dự đoán từng ảnh test, cho so sánh ghép cặp (gtsrb.compare); .npz không vào Git, chép lên Drive
    np.savez_compressed(out_dir / "eval" / "preds" / f"{exp}_s{seed}.npz", **preds)

    eff_path = out_dir / "efficiency.csv"
    eff = pd.read_csv(eff_path)[EFF_COLS] if eff_path.exists() else pd.DataFrame(columns=EFF_COLS)  # bỏ cột cũ (device)
    eff = eff[~((eff["exp"] == exp) & (eff["seed"] == seed))]  # chạy lại thì thay dòng cũ
    ms = latency_ms(model, device, cfg["data"]["img_size"], runs=latency_runs)
    dev = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"  # chỉ in ra màn hình, ghi máy đo vào báo cáo
    new = pd.DataFrame([dict(exp=exp, seed=seed, params=sum(p.numel() for p in model.parameters()),
                             latency_ms=round(ms, 3))])
    eff = new if eff.empty else pd.concat([eff, new], ignore_index=True)
    eff.sort_values(["exp", "seed"]).to_csv(eff_path, index=False)
    print(f"{run_dir.name}  latency {ms:.2f} ms/ảnh ({dev})")
    return df


def main(argv=None):
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True, help="một hoặc nhiều thư mục run, ví dụ runs/e2_s42")
    ap.add_argument("--conditions", default="orig,dark,blur")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cpu", action="store_true", help="chạy trên CPU (latency sẽ khác GPU)")
    a = ap.parse_args(argv)

    conditions = [c.strip() for c in a.conditions.split(",") if c.strip()]
    bad = [c for c in conditions if c not in CONDITIONS]
    if bad:
        raise SystemExit(f"Điều kiện không hợp lệ: {bad}. Chọn trong {list(CONDITIONS)}")
    require_tag()
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    torch.backends.cudnn.benchmark = False
    return [evaluate_run(Path(r), conditions, Path(a.out), device) for r in a.run]


if __name__ == "__main__":
    main()
