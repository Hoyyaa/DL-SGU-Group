"""Kết luận các RQ theo tiêu chí đã chốt trong docs/RQ.md (đọc file đó trước).

    python -m gtsrb.compare                       # đọc results/eval/preds/*.npz -> results/rq_compare.csv

Mỗi so sánh "A tốt hơn B" (A là mô hình mà giả thuyết cho là tốt hơn) trên một độ đo:
- orig: Macro-F1 test ở ảnh gốc;
- dark / blur: trung bình Macro-F1 trên 3 mức tối / 3 mức mờ của CONDITIONS.

delta = trung bình 3 seed của A trừ trung bình 3 seed của B. Kết luận "ủng hộ" khi đủ CẢ BA:
1. delta của từng cặp seed (42-42, 43-43, 44-44) cùng dấu với delta;
2. khoảng tin cậy 95% bootstrap ghép cặp trên ảnh test (cùng tập ảnh lấy lại cho mọi mô hình) không chứa 0;
3. |delta| >= MIN_DELTA.
Đủ ba điều kiện nhưng delta < 0 thì "ngược giả thuyết"; thiếu bất kỳ điều kiện nào thì "chưa đủ chứng cứ".
Các hằng số dưới đây đã chốt trước khi chấm test: không sửa sau khi đã thấy kết quả.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gtsrb.data.corruptions import CONDITIONS, level_str
from gtsrb.evaluate import pred_key
from gtsrb.utils.console import utf8_console

SEEDS = [42, 43, 44]
MIN_DELTA = 0.005      # khoảng 2 lần std theo seed của val Macro-F1 ở E2 (0,0024); chốt trước khi chấm test
N_BOOT = 2000
BOOT_SEED = 0
NUM_CLASSES = 43

# (rq, vai trò, A, B, độ đo). Giả thuyết: A > B.
COMPARISONS = [
    ("RQ1", "chính", "e2", "e1", "orig"),    # ResNet-18 so với CNN nhỏ
    ("RQ2", "chính", "e2", "e6", "orig"),    # có so với không có skip connection
    ("RQ3a", "chính", "e2", "e3", "dark"),   # aug độ sáng giúp với ảnh tối
    ("RQ3b", "chính", "e2", "e4", "blur"),   # aug làm mờ giúp với ảnh mờ
    ("RQ3c", "chính", "e2", "e5", "dark"),   # aug quang học (sáng + mờ) so với chỉ hình học
    ("RQ3c", "chính", "e2", "e5", "blur"),
    ("RQ3a", "phụ", "e2", "e3", "orig"),     # aug có làm giảm điểm ở ảnh gốc không (chỉ để thảo luận)
    ("RQ3b", "phụ", "e2", "e4", "orig"),
    ("RQ3c", "phụ", "e2", "e5", "orig"),
]
COLS = ["rq", "role", "a", "b", "metric", "a_mean", "b_mean", "delta", "seed_deltas", "same_sign",
        "ci_lo", "ci_hi", "verdict"]


def metric_keys(metric: str) -> list:
    """Các mảng dự đoán dùng cho một độ đo: orig -> ["orig_-"], dark -> 3 mức tối, blur -> 3 mức mờ."""
    return [pred_key(metric, level_str(metric, lv)) for lv in CONDITIONS[metric]]


def macro_f1(y: np.ndarray, p: np.ndarray, w=None, k: int = NUM_CLASSES) -> float:
    """Macro-F1 có trọng số mẫu (w = số lần mỗi ảnh được lấy lại). w=None cho kết quả như sklearn
    f1_score(average="macro", zero_division=0): trung bình trên các lớp có trong y hoặc p."""
    cm = np.bincount(y * k + p, weights=w, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)          # 2tp + fp + fn
    used = denom > 0
    return float((2 * tp[used] / denom[used]).mean())


def load_preds(pred_dir: Path, exp: str) -> list:
    """Danh sách dict dự đoán của 3 seed (theo thứ tự SEEDS). Thiếu seed thì báo lỗi."""
    out = []
    for s in SEEDS:
        f = pred_dir / f"{exp}_s{s}.npz"
        if not f.exists():
            raise FileNotFoundError(f"Thiếu {f}: chạy python -m gtsrb.evaluate --run runs/{exp}_s{s}")
        with np.load(f) as z:
            out.append({k: z[k].astype(np.int64) for k in z.files})
    return out


def score(run: dict, keys: list, w=None) -> float:
    return float(np.mean([macro_f1(run["y"], run[k], w) for k in keys]))


def compare(a_runs: list, b_runs: list, metric: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    keys = metric_keys(metric)
    y = a_runs[0]["y"]
    if any(not np.array_equal(r["y"], y) for r in a_runs + b_runs):
        raise ValueError("Các run không chấm trên cùng một tập test (y khác nhau)")
    a = np.array([score(r, keys) for r in a_runs])
    b = np.array([score(r, keys) for r in b_runs])
    deltas = a - b
    delta = float(a.mean() - b.mean())

    rng = np.random.default_rng(seed)
    n = len(y)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)   # cùng mẫu cho mọi mô hình
        boot[i] = np.mean([score(r, keys, w) for r in a_runs]) - np.mean([score(r, keys, w) for r in b_runs])
    lo, hi = np.percentile(boot, [2.5, 97.5])

    same_sign = bool(np.all(np.sign(deltas) == np.sign(delta)) and delta != 0)
    ci_ok = lo > 0 or hi < 0
    if same_sign and ci_ok and abs(delta) >= MIN_DELTA:
        verdict = "ủng hộ" if delta > 0 else "ngược giả thuyết"
    else:
        verdict = "chưa đủ chứng cứ"
    return dict(a_mean=round(float(a.mean()), 5), b_mean=round(float(b.mean()), 5), delta=round(delta, 5),
                seed_deltas=";".join(f"{s}:{d:+.5f}" for s, d in zip(SEEDS, deltas)), same_sign=same_sign,
                ci_lo=round(float(lo), 5), ci_hi=round(float(hi), 5), verdict=verdict)


def main(argv=None):
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/eval/preds")
    ap.add_argument("--out", default="results/rq_compare.csv")
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)

    cache, rows = {}, []
    for rq, role, ea, eb, metric in COMPARISONS:
        try:
            for e in (ea, eb):
                if e not in cache:
                    cache[e] = load_preds(Path(a.preds), e)
        except FileNotFoundError as err:
            print(f"Bỏ qua {rq} {ea} vs {eb} ({metric}): {err}")
            continue
        r = dict(rq=rq, role=role, a=ea, b=eb, metric=metric, **compare(cache[ea], cache[eb], metric, a.n_boot))
        rows.append(r)
        print(f"{rq:5s} {role:5s} {ea} vs {eb} {metric:4s}  delta {r['delta']:+.4f}  "
              f"CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  {r['seed_deltas']}  -> {r['verdict']}")
    df = pd.DataFrame(rows, columns=COLS)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print("đã ghi", a.out)
    return df


if __name__ == "__main__":
    main()
