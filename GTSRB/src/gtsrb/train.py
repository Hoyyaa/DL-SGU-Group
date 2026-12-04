"""Huấn luyện một cấu hình với một seed.

    python -m gtsrb.train --config configs/e1_small_cnn.yaml --seed 42 --out_dir runs
    python -m gtsrb.train --config configs/e1_small_cnn.yaml --seed 42 --out_dir runs_smoke --fast
    # theo dõi trên Weights & Biases (loss, metric, gradient, trọng số):
    python -m gtsrb.train --config configs/e2_resnet18.yaml --seed 42 --out_dir runs --wandb
    # Colab ngắt giữa chừng: chạy lại ĐÚNG lệnh cũ, thêm --resume
    python -m gtsrb.train --config configs/e1_small_cnn.yaml --seed 42 --out_dir runs --resume

Kết quả nằm trong <out_dir>/<name>_s<seed>/: best.pt, last.pt, config.yaml, log.csv, env.json, train.log
(và wandb.json nếu bật --wandb). Chỉ dùng tập train và val. Tập test không được đụng tới ở đây.
"""
import argparse
import csv
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score

from gtsrb.data.dataset import build_dataloaders
from gtsrb.models import build_model
from gtsrb.utils.config import ROOT, load_config
from gtsrb.utils.console import tee_output, utf8_console
from gtsrb.utils.seed import set_seed
from gtsrb.utils.tracking import Tracker

# train_acc, train_macro_f1 thêm vào cuối để code đọc theo tên cột cũ không bị ảnh hưởng
LOG_COLS = ["epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1", "lr", "sec", "train_acc", "train_macro_f1"]


def env_info(model) -> dict:
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    status = git("status", "--porcelain", "--", ".")  # chỉ xét GTSRB/, không tính thay đổi ở đồ án khác trong repo
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": status not in ("", "unknown"),  # true = có thay đổi chưa commit
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "params": sum(p.numel() for p in model.parameters()),
    }


def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> None:
    # torch.load(map_location=cuda) đưa cả trạng thái RNG lên GPU, nhưng hàm set chỉ nhận tensor CPU
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"].cpu())
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


def scores(labels: np.ndarray, preds: np.ndarray):
    """(accuracy, Macro-F1)."""
    return float((preds == labels).mean()), float(f1_score(labels, preds, average="macro", zero_division=0))


def train_epoch(model, loader, optimizer, scaler, criterion, device, use_amp, tracker, step):
    """Một epoch. Trả về (loss, acc, Macro-F1 trung bình trên train, số bước đã chạy tính từ đầu run).

    acc/F1 train tính trên chính các batch vừa học (ảnh đã augmentation, trọng số đổi dần trong epoch), nên chỉ
    là số gần đúng, đủ để nhìn khoảng cách train–val (overfit), không dùng để so trực tiếp với val.
    """
    model.train()
    loss_sum, n, preds, labels = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)
            loss = criterion(out, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss = {loss.item()} ở bước {step}. Thử giảm lr hoặc tắt amp trong config.")
        scaler.scale(loss).backward()
        step += 1
        if tracker.wants_step(step):
            scaler.unscale_(optimizer)  # gradient thật (chưa nhân hệ số AMP) trước khi đo
            tracker.log_step(model, step, loss.item(), optimizer.param_groups[0]["lr"], scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * len(y)
        n += len(y)
        preds.append(out.detach().argmax(1).cpu())
        labels.append(y.cpu())
    acc, macro_f1 = scores(torch.cat(labels).numpy(), torch.cat(preds).numpy())
    return loss_sum / n, acc, macro_f1, step


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    loss_sum, preds, labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += criterion(out, y).item() * len(y)
        preds.append(out.argmax(1).cpu())
        labels.append(y.cpu())
    labels = torch.cat(labels).numpy()
    return (loss_sum / len(labels), *scores(labels, torch.cat(preds).numpy()))


def main(argv=None) -> Path:
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--fast", action="store_true", help="~10%% dữ liệu, tối đa 2 epoch: chỉ để thử pipeline")
    ap.add_argument("--resume", action="store_true", help="tiếp tục từ last.pt")
    ap.add_argument("--stop_after", type=int, default=0, help="(dùng để thử --resume) dừng sau N epoch")
    ap.add_argument("--wandb", action="store_true", help="ghi metric, gradient, trọng số lên Weights & Biases")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, overrides={"seed": a.seed})  # seed luôn lấy từ --seed
    if a.fast:
        cfg["train"]["epochs"] = min(cfg["train"]["epochs"], 2)
    set_seed(a.seed)

    run_dir = Path(a.out_dir) / f"{cfg['name']}_s{a.seed}"
    if (run_dir / "last.pt").exists() and not a.resume:
        raise SystemExit(f"{run_dir} đã có kết quả. Thêm --resume để chạy tiếp, hoặc xóa thư mục nếu muốn chạy lại từ đầu.")
    run_dir.mkdir(parents=True, exist_ok=True)
    with tee_output(run_dir / "train.log"):  # bản chữ của mọi thứ in ra màn hình, kể cả lỗi
        return _run(a, cfg, run_dir)


def _run(a, cfg: dict, run_dir: Path) -> Path:
    t = cfg["train"]
    last_path, best_path, log_path = run_dir / "last.pt", run_dir / "best.pt", run_dir / "log.csv"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(t.get("amp", False)) and device.type == "cuda"
    train_loader, val_loader = build_dataloaders(cfg, fast=a.fast)

    model = build_model(cfg["model"]["name"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"])
                 if t.get("scheduler") == "cosine" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_f1, step = 1, -1.0, 0
    if a.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_f1 = ck["epoch"] + 1, ck["best_f1"]
        step = ck.get("step", (start_epoch - 1) * len(train_loader))
        if "rng" in ck:  # last.pt cũ không có rng: vẫn chạy tiếp được, chỉ không lặp lại y hệt
            set_rng_state(ck["rng"])
        print(f"Tiếp tục từ epoch {start_epoch}")

    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    env = {**env_info(model), "fast": a.fast}  # fast=true: run thử pipeline, không dùng làm số liệu
    if not (run_dir / "env.json").exists():
        (run_dir / "env.json").write_text(json.dumps(env, indent=2))
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(LOG_COLS)
    with open(log_path, newline="") as f:  # resume run cũ (chưa có cột train_acc...): giữ nguyên tiêu đề cũ
        log_cols = next(csv.reader(f))

    tracker = Tracker(cfg, run_dir, model, enabled=a.wandb)
    try:
        for epoch in range(start_epoch, t["epochs"] + 1):
            t0 = time.time()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc, train_f1, step = train_epoch(model, train_loader, optimizer, scaler, criterion,
                                                                device, use_amp, tracker, step)
            val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
            if scheduler is not None:
                scheduler.step()
            sec = time.time() - t0

            row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_acc=val_acc,
                       val_macro_f1=val_f1, lr=lr, sec=sec, train_acc=train_acc, train_macro_f1=train_f1)
            fmt = {k: f"{v:.5f}" for k, v in row.items()}
            fmt.update(epoch=epoch, lr=f"{lr:.6g}", sec=f"{sec:.1f}")
            with open(log_path, "a", newline="") as f:
                csv.DictWriter(f, log_cols, extrasaction="ignore").writerow(fmt)
            tracker.log_epoch(step, row)
            print(f"epoch {epoch}/{t['epochs']}  train_loss {train_loss:.4f}  train_f1 {train_f1:.4f}  "
                  f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  val_macro_f1 {val_f1:.4f}  ({sec:.0f}s)")

            if val_f1 > best_f1:  # chọn checkpoint theo Macro-F1 trên val (ảnh gốc), không dùng test
                best_f1 = val_f1
                torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val_macro_f1": val_f1},
                           best_path)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler is not None else None,
                        "scaler": scaler.state_dict(), "epoch": epoch, "best_f1": best_f1, "step": step,
                        "rng": rng_state()}, last_path)

            if a.stop_after and epoch >= a.stop_after:
                print(f"Dừng sau epoch {epoch} theo --stop_after")
                break
    except BaseException:  # lỗi hoặc Ctrl+C: đánh dấu run thất bại trên wandb rồi báo lỗi như bình thường
        tracker.finish(best_f1, env["params"], failed=True)
        raise
    tracker.finish(best_f1, env["params"])

    print(f"Xong. best val_macro_f1 = {best_f1:.4f}. Kết quả ở {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
