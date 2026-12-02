"""Tuning lr x weight_decay cho một config (B2), chọn theo Macro-F1 val. Không dùng tập test.

    python -m gtsrb.tune --config configs/e2_resnet18.yaml --seed 42 --epochs 10 --out_dir runs_tune --wandb

Mỗi ô lưới là một run train.py bình thường, tên <name>_lr<lr>_wd<wd>_s<seed>. Chạy lại đúng lệnh
khi bị ngắt: ô nào xong rồi thì bỏ qua, ô dở dang thì chạy tiếp từ last.pt.
Kết quả: <out_dir>/tune_<name>_s<seed>.csv. Chọn xong thì sửa tay configs/base.yaml (hoặc config E1).

Với --wandb: mọi ô lưới nằm chung group `tune_<name>_s<seed>` (job_type "tune") để so đường val/macro_f1
và gradient trên cùng biểu đồ; thêm một run "<group>_summary" chứa bảng kết quả lưới, biểu đồ cột Macro-F1
và lr / weight_decay tốt nhất.
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from gtsrb import train
from gtsrb.utils.config import ROOT, load_config
from gtsrb.utils.console import utf8_console


def resolve(config: str) -> Path:
    p = Path(config)
    return p if p.is_absolute() or p.exists() else ROOT / p


def grid_configs(src: Path, name: str, lrs, wds, epochs: int, out_dir: Path, group: str):
    """Ghi một file yaml nhỏ cho mỗi ô lưới, kế thừa config gốc qua `_base_`."""
    cfg_dir = out_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for lr in lrs:
        for wd in wds:
            cfg = {"_base_": str(src.resolve()), "name": f"{name}_lr{lr:g}_wd{wd:g}",
                   "train": {"lr": lr, "weight_decay": wd, "epochs": epochs},
                   "wandb": {"group": group, "job_type": "tune", "tags": ["tune"]}}
            p = cfg_dir / f"{cfg['name']}.yaml"
            p.write_text(yaml.safe_dump(cfg, sort_keys=False))
            yield lr, wd, p


def log_summary(df: pd.DataFrame, cfg: dict, group: str, out_dir: Path) -> None:
    """Một run wandb riêng tổng kết cả lưới: bảng, biểu đồ cột, cấu hình tốt nhất."""
    import wandb

    w = cfg.get("wandb", {})
    run = wandb.init(project=w.get("project", "gtsrb"), entity=w.get("entity"), group=group,
                     job_type="tune-summary", name=f"{group}_summary", tags=["tune", cfg["model"]["name"]],
                     config={"model": cfg["model"]["name"], "grid_lr": sorted(df["lr"].unique().tolist()),
                             "grid_weight_decay": sorted(df["weight_decay"].unique().tolist())},
                     dir=str(out_dir))
    table = wandb.Table(dataframe=df.astype({"lr": str, "weight_decay": str}))
    run.log({"tune/results": table,
             "tune/val_macro_f1": wandb.plot.bar(table, "run", "val_macro_f1", title="Val Macro-F1 per grid cell")})
    best = df.iloc[0]
    run.summary.update({"best_lr": float(best["lr"]), "best_weight_decay": float(best["weight_decay"]),
                        "best_val_macro_f1": float(best["val_macro_f1"]), "best_run": best["run"]})
    run.finish()


def main(argv=None) -> pd.DataFrame:
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-4])
    ap.add_argument("--wds", type=float, nargs="+", default=[1e-4, 1e-2])
    ap.add_argument("--out_dir", default="runs_tune")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args(argv)

    out_dir, src = Path(a.out_dir), resolve(a.config)
    cfg = load_config(src)
    name, group = cfg["name"], f"tune_{cfg['name']}_s{a.seed}"
    rows = []
    for lr, wd, cfg_path in grid_configs(src, name, a.lrs, a.wds, a.epochs, out_dir, group):
        args = ["--config", str(cfg_path), "--seed", str(a.seed), "--out_dir", str(out_dir), "--resume"]
        run_dir = train.main(args + (["--wandb"] if a.wandb else []))
        log = pd.read_csv(run_dir / "log.csv")
        best = log.loc[log["val_macro_f1"].idxmax()]
        rows.append({"run": run_dir.name, "lr": lr, "weight_decay": wd, "best_epoch": int(best["epoch"]),
                     "val_macro_f1": best["val_macro_f1"], "val_acc": best["val_acc"]})

    df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    out = out_dir / f"{group}.csv"
    df.to_csv(out, index=False)
    if a.wandb:
        log_summary(df, cfg, group, out_dir)
    print(df.to_string(index=False))
    print(f"\nTốt nhất trên val: lr={df.iloc[0]['lr']:g}, weight_decay={df.iloc[0]['weight_decay']:g}  -> {out}")
    return df


if __name__ == "__main__":
    main()
