"""Dòng gradient theo độ sâu: ResNet-18 so với Plain-18 lúc khởi tạo (B, câu hỏi RQ2 về skip connection).

    python -m gtsrb.models.gradflow --seed 42 --wandb
    python -m gtsrb.models.gradflow --data random          # chưa có cache: dùng ảnh ngẫu nhiên

Với mỗi mô hình: khởi tạo theo seed, cho qua vài batch train (không cập nhật trọng số), đo chuẩn L2
gradient của từng khối từ stem tới head rồi lấy trung bình theo batch. Script chỉ đo, không giả định
trước kết quả: với BatchNorm và độ sâu 18, gradient lúc khởi tạo chưa chắc đã "biến mất" ở Plain-18;
kết luận cho RQ2 phải dựa trên số đo này cùng với grad_norm/* trong suốt quá trình huấn luyện.
Chỉ dùng tập train. Kết quả: results/gradflow_s<seed>.csv, và biểu đồ trên wandb nếu có --wandb.
Theo dõi suốt quá trình huấn luyện thì xem grad_norm/* của các run E2 và E6 trên wandb.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from gtsrb.models import build_model
from gtsrb.utils.config import ROOT, load_config
from gtsrb.utils.console import utf8_console
from gtsrb.utils.seed import set_seed
from gtsrb.utils.tracking import grad_stats


def batches(cfg: dict, data: str, n: int, batch_size: int):
    if data == "random":  # chỉ để thử script, không dùng làm kết quả báo cáo
        g = torch.Generator().manual_seed(0)
        return [(torch.rand(batch_size, 3, 64, 64, generator=g), torch.randint(0, 43, (batch_size,), generator=g))
                for _ in range(n)]
    from gtsrb.data.dataset import build_dataloaders

    cfg = {**cfg, "train": {**cfg["train"], "batch_size": batch_size, "num_workers": 0}}
    train_loader, _ = build_dataloaders(cfg, fast=True)
    out = []
    for x, y in train_loader:
        out.append((x, y))
        if len(out) == n:
            break
    return out


def grad_flow(name: str, data, seed: int, device) -> pd.DataFrame:
    """Chuẩn gradient từng khối (theo thứ tự từ đầu vào tới đầu ra), trung bình trên các batch."""
    set_seed(seed)
    model = build_model(name).to(device).train()
    criterion = nn.CrossEntropyLoss()
    per_batch = []
    for x, y in data:
        model.zero_grad(set_to_none=True)
        criterion(model(x.to(device)), y.to(device)).backward()
        per_batch.append({k.split("/", 1)[1]: v for k, v in grad_stats(model).items() if k.startswith("grad_norm/")})
    df = pd.DataFrame(per_batch).mean().rename("grad_norm").reset_index().rename(columns={"index": "block"})
    df.insert(0, "model", name)
    df.insert(1, "depth", range(len(df)))
    df["ratio_to_last"] = df["grad_norm"] / df["grad_norm"].iloc[-2]   # so với khối conv cuối (bỏ head)
    return df


def log_wandb(df: pd.DataFrame, cfg: dict, seed: int, data: str, out_dir: Path) -> str:
    import wandb

    w = cfg.get("wandb", {})
    run = wandb.init(project=w.get("project", "gtsrb"), entity=w.get("entity"), job_type="gradflow",
                     name=f"gradflow_s{seed}", group="gradflow", tags=["gradflow", *df["model"].unique()],
                     config={"seed": seed, "data": data}, dir=str(out_dir))
    models = list(df["model"].unique())
    first = df[df["model"] == models[0]]
    run.log({
        "gradflow/table": wandb.Table(dataframe=df),
        "gradflow/grad_norm_by_depth": wandb.plot.line_series(
            xs=first["depth"].tolist(), ys=[df[df["model"] == m]["grad_norm"].tolist() for m in models],
            keys=models, title="Gradient norm by depth (init)", xname="block (stem -> head)"),
    })
    for m in models:
        d = df[df["model"] == m]
        run.summary[f"{m}/first_to_last_conv"] = float(d["ratio_to_last"].iloc[0])
    url = run.url or "offline (wandb sync để đẩy lên)"
    run.finish()
    return url


def main(argv=None) -> pd.DataFrame:
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--models", nargs="+", default=["resnet18", "plain18"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batches", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--data", choices=["real", "random"], default="real")
    ap.add_argument("--out", default=None, help="mặc định results/gradflow_s<seed>.csv")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(a.seed)   # cùng seed -> cùng các batch (thứ tự xáo và aug), chạy lại ra cùng số
    data = batches(cfg, a.data, a.batches, a.batch_size)
    df = pd.concat([grad_flow(m, data, a.seed, device) for m in a.models], ignore_index=True)

    out = Path(a.out) if a.out else ROOT / f"results/gradflow_s{a.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.pivot(index=["depth", "block"], columns="model", values="grad_norm").to_string(float_format="%.4f"))
    print(f"\nĐã ghi {out}" + (" (dữ liệu ngẫu nhiên, không dùng cho báo cáo)" if a.data == "random" else ""))
    if a.wandb:
        print(f"W&B: {log_wandb(df, cfg, a.seed, a.data, out.parent)}")
    return df


if __name__ == "__main__":
    main()
