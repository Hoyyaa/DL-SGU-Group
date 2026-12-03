"""Tổng hợp các run huấn luyện từ log.csv, config.yaml, env.json (chỉ số trên VAL, không đụng tập test).

    python -m gtsrb.summarize                 # đọc runs/*, ghi results/runs_summary.csv và results/exp_summary.csv
    python -m gtsrb.summarize --runs runs_tune --out results/tune

runs_summary.csv: mỗi run một dòng, gồm epoch tốt nhất (theo val Macro-F1, giống cách train.py chọn best.pt),
val Macro-F1 / acc ở epoch đó, train Macro-F1 và khoảng cách train−val (nếu log có cột này), thời gian chạy, commit.
exp_summary.csv: gộp theo thí nghiệm (E1..E6) qua các seed, mean ± std (độ lệch chuẩn mẫu, ddof=1).
Chỉ gộp run đã chạy đủ epoch và không phải --fast. Cột any_dirty=True nghĩa là có run chạy khi code chưa commit.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from gtsrb.utils.console import utf8_console


def summarize_run(run_dir: Path) -> dict:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    env_path = run_dir / "env.json"
    env = json.loads(env_path.read_text()) if env_path.exists() else {}
    log = pd.read_csv(run_dir / "log.csv")
    planned = int(cfg["train"]["epochs"])
    row = {"run": run_dir.name, "exp": cfg["name"], "seed": cfg.get("seed"), "model": cfg["model"]["name"],
           "epochs_done": len(log), "epochs_planned": planned, "complete": len(log) >= planned,
           "fast": bool(env.get("fast", False)), "git_commit": str(env.get("git_commit", ""))[:8],
           "git_dirty": env.get("git_dirty")}
    if log.empty:
        return row
    b = log.loc[log["val_macro_f1"].idxmax()]  # lần đạt max đầu tiên, khớp điều kiện `>` khi lưu best.pt
    train_f1 = b["train_macro_f1"] if "train_macro_f1" in log else float("nan")  # log cũ chưa có cột này
    row.update(best_epoch=int(b["epoch"]), val_macro_f1=b["val_macro_f1"], val_acc=b["val_acc"],
               train_macro_f1=train_f1, gap_macro_f1=train_f1 - b["val_macro_f1"],
               last_val_macro_f1=log["val_macro_f1"].iloc[-1], minutes=log["sec"].sum() / 60)
    return row


def summarize(runs_dir: Path):
    rows = [summarize_run(d) for d in sorted(Path(runs_dir).iterdir())
            if (d / "log.csv").exists() and (d / "config.yaml").exists()]
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs, runs
    ok = runs[runs["complete"] & ~runs["fast"]]
    exps = ok.groupby("exp").agg(
        model=("model", "first"), n=("seed", "size"), seeds=("seed", lambda s: " ".join(map(str, sorted(s)))),
        val_f1_mean=("val_macro_f1", "mean"), val_f1_std=("val_macro_f1", "std"),
        val_f1_min=("val_macro_f1", "min"), val_f1_max=("val_macro_f1", "max"),
        gap_mean=("gap_macro_f1", "mean"), best_epoch_mean=("best_epoch", "mean"),
        minutes_mean=("minutes", "mean"), any_dirty=("git_dirty", lambda s: bool(s.fillna(True).any())),
        commits=("git_commit", lambda s: " ".join(sorted(set(s)))),
    ).reset_index()
    return runs, exps


def main(argv=None):
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="thư mục chứa các run (<name>_s<seed>/)")
    ap.add_argument("--out", default="results", help="nơi ghi runs_summary.csv và exp_summary.csv")
    a = ap.parse_args(argv)

    runs, exps = summarize(Path(a.runs))
    if runs.empty:
        raise SystemExit(f"Không tìm thấy run nào (log.csv + config.yaml) trong {a.runs}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs_summary.csv", index=False, float_format="%.5f")
    exps.to_csv(out / "exp_summary.csv", index=False, float_format="%.5f")

    skipped = runs[~runs["complete"] | runs["fast"]]
    if len(skipped):
        print("Bỏ qua khi gộp (chưa đủ epoch hoặc --fast):", ", ".join(skipped["run"]))
    for r in exps.itertuples():
        std = 0.0 if pd.isna(r.val_f1_std) else r.val_f1_std
        print(f"{r.exp:<6} {r.model:<10} n={r.n} (seed {r.seeds})  val Macro-F1 {r.val_f1_mean:.4f} ± {std:.4f}"
              f"  best epoch ~{r.best_epoch_mean:.1f}  ~{r.minutes_mean:.0f} phút/run"
              + ("  [CÓ RUN git_dirty]" if r.any_dirty else ""))
    print(f"Đã ghi {out / 'runs_summary.csv'} và {out / 'exp_summary.csv'}")
    return runs, exps


if __name__ == "__main__":
    main()
