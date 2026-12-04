"""Theo dõi huấn luyện bằng Weights & Biases (wandb). Bật bằng `python -m gtsrb.train ... --wandb`.

Ghi lên wandb:
- mỗi epoch: loss/acc/Macro-F1 của train và val, khoảng cách train−val (gap/), lr (trục x là epoch);
- mỗi `log_every` bước: loss, lr, AMP scale, chuẩn gradient toàn mạng và từng khối,
  chuẩn trọng số từng khối, tỉ lệ grad/weight (thấy được gradient biến mất / bùng nổ theo độ sâu);
- `wandb.watch`: histogram trọng số và gradient của mọi lớp mỗi `watch_freq` bước.

Không có `--wandb` thì Tracker không làm gì, nên train.py vẫn chạy khi không cài wandb hoặc không có mạng.
Không có mạng: đặt biến môi trường WANDB_MODE=offline, sau đó `wandb sync <run_dir>/wandb/offline-run-*`.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import torch


def block_name(param_name: str) -> str:
    """'net.layers.2.1.conv1.weight' -> 'net.layers.2.1'; 'net.stem.0.weight' -> 'net.stem.0'.

    Gom tham số theo khối (BasicBlock của ResNet, conv_block của SmallCNN) để biểu đồ không quá rối.
    """
    parts = param_name.split(".")
    keep = 2
    while keep < len(parts) - 1 and parts[keep].isdigit():
        keep += 1
    return ".".join(parts[:keep])


@torch.no_grad()
def grad_stats(model) -> dict:
    """Chuẩn L2 của gradient và trọng số theo từng khối, cùng chuẩn gradient toàn mạng."""
    g2, w2 = defaultdict(float), defaultdict(float)
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        b = block_name(name)
        g2[b] += p.grad.detach().float().pow(2).sum().item()
        w2[b] += p.detach().float().pow(2).sum().item()
    out = {"grad/global_norm": math.sqrt(sum(g2.values()))}
    for b in g2:
        gn, wn = math.sqrt(g2[b]), math.sqrt(w2[b])
        out[f"grad_norm/{b}"] = gn
        out[f"weight_norm/{b}"] = wn
        out[f"grad_to_weight/{b}"] = gn / (wn + 1e-12)
    return out


class Tracker:
    def __init__(self, cfg: dict, run_dir: Path, model, enabled: bool):
        self.run = None
        w = cfg.get("wandb", {})
        self.log_every = int(w.get("log_every", 50))
        if not enabled:
            return
        try:
            import wandb
        except ImportError as e:
            raise SystemExit("Đã bật --wandb nhưng chưa cài wandb: pip install wandb") from e

        # giữ id trong thư mục run để --resume ghi tiếp vào đúng run cũ trên wandb
        id_file = run_dir / "wandb.json"
        run_id = json.loads(id_file.read_text())["id"] if id_file.exists() else None  # None: wandb tự sinh id
        self.run = wandb.init(
            project=w.get("project", "gtsrb"), entity=w.get("entity"), id=run_id, resume="allow",
            # group / job_type / tags đổi được qua cfg["wandb"] (tune.py gom các ô lưới vào một group)
            name=run_dir.name, group=w.get("group", cfg["name"]), job_type=w.get("job_type", "train"),
            tags=[cfg["model"]["name"], *w.get("tags", [])], config=cfg, dir=str(run_dir),
        )
        id_file.write_text(json.dumps({"id": self.run.id, "url": self.run.url}, indent=2))
        self.run.define_metric("epoch")
        for prefix in ("train/*", "val/*", "gap/*", "lr"):
            self.run.define_metric(prefix, step_metric="epoch")
        self.run.watch(model, log="all", log_freq=int(w.get("watch_freq", 200)))

    @property
    def enabled(self) -> bool:
        return self.run is not None

    def wants_step(self, step: int) -> bool:
        return self.run is not None and step % self.log_every == 0

    def log_step(self, model, step: int, loss: float, lr: float, amp_scale: float):
        """Gọi sau backward (gradient đã unscale), trước optimizer.step."""
        self.run.log({"step/train_loss": loss, "step/lr": lr, "step/amp_scale": amp_scale, **grad_stats(model)},
                     step=step)

    def log_epoch(self, step: int, row: dict):
        if self.run is not None:
            self.run.log({"epoch": row["epoch"], "lr": row["lr"], "train/loss": row["train_loss"],
                          "val/loss": row["val_loss"], "val/acc": row["val_acc"],
                          "val/macro_f1": row["val_macro_f1"], "train/epoch_sec": row["sec"],
                          "train/acc": row["train_acc"], "train/macro_f1": row["train_macro_f1"],
                          "gap/macro_f1": row["train_macro_f1"] - row["val_macro_f1"]}, step=step)

    def finish(self, best_f1: float, params: int, failed: bool = False):
        if self.run is not None:
            self.run.summary["best_val_macro_f1"] = best_f1
            self.run.summary["params"] = params
            self.run.finish(exit_code=1 if failed else 0)
            self.run = None
