"""Đọc log huấn luyện và kết quả test của 18 run, kiểu vẽ dùng chung cho notebook 03, 04, 05 và báo cáo.

Chỉ đọc file đã có trong results/ (log.csv, eval/*.csv, efficiency.csv, rq_compare.csv). Không chấm lại test.
"""
from pathlib import Path

import pandas as pd

from gtsrb.utils.config import ROOT

RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
EXPS = ["e1", "e2", "e3", "e4", "e5", "e6"]
SEEDS = [42, 43, 44]
LABEL = {
    "e1": "E1 SmallCNN",
    "e2": "E2 ResNet-18",
    "e3": "E3 bỏ aug sáng",
    "e4": "E4 bỏ aug mờ",
    "e5": "E5 chỉ aug hình học",
    "e6": "E6 Plain-18",
}
# Màu cố định theo thí nghiệm (không đổi giữa các hình), đã kiểm tra phân biệt được với người mù màu.
COLOR = {"e1": "#257de0", "e2": "#f47230", "e3": "#00b894", "e4": "#f2a600", "e5": "#ee7fac", "e6": "#008a17"}
MARKER = {"e1": "o", "e2": "s", "e3": "^", "e4": "v", "e5": "D", "e6": "P"}   # mã hóa phụ, không chỉ dựa vào màu
INK, INK2 = "#191919", "#666666"
CONDITIONS = ["orig_-", "dark_0.70", "dark_0.55", "dark_0.35", "blur_1.0", "blur_1.5", "blur_2.5"]


def style():
    """Kiểu matplotlib chung: lưới mờ, chữ xám cho trục, lưu hình 200 dpi."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    })
    FIG.mkdir(parents=True, exist_ok=True)


def load_logs(res: Path = RES) -> pd.DataFrame:
    """log.csv của 18 run gộp lại, thêm cột exp, seed. Run cũ thiếu train_acc / train_macro_f1 thì để NaN."""
    frames = []
    for e in EXPS:
        for s in SEEDS:
            d = pd.read_csv(res / f"{e}_s{s}" / "log.csv")
            frames.append(d.assign(exp=e, seed=s))
    return pd.concat(frames, ignore_index=True)


def load_eval(res: Path = RES) -> pd.DataFrame:
    """results/eval/*.csv gộp lại, thêm cột cond = "<condition>_<level>" (ví dụ "dark_0.35")."""
    frames = [pd.read_csv(res / "eval" / f"{e}_s{s}.csv", dtype={"level": str}) for e in EXPS for s in SEEDS]
    df = pd.concat(frames, ignore_index=True)
    df["cond"] = df["condition"] + "_" + df["level"]
    return df


def mean_std(df: pd.DataFrame, value: str, by) -> pd.DataFrame:
    """Trung bình và độ lệch chuẩn (ddof=1) theo 3 seed."""
    return df.groupby(by)[value].agg(["mean", "std"]).reset_index()


def fmt(mean: float, std: float, nd: int = 4) -> str:
    return f"{mean:.{nd}f} ± {std:.{nd}f}"
