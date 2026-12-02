"""File Excel quản lý đồ án (4 sheet): Phân công, Nhật ký huấn luyện, Sự cố, Mô hình.

    python -m gtsrb.report --runs runs /content/drive/MyDrive/gtsrb/runs --out docs/quan_ly_do_an.xlsx

- "Nhật ký huấn luyện" và "Mô hình" được tạo lại mỗi lần chạy từ thư mục run thật (log.csv, env.json,
  config.yaml, wandb.json) và từ code. Ô nền vàng là ô điền tay, được giữ lại khi tạo lại.
- "Phân công" và "Sự cố" chỉ tạo lần đầu; sau đó nhóm tự sửa, script không ghi đè.
"""
import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import yaml
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from gtsrb.utils.config import ROOT, load_config
from gtsrb.utils.console import utf8_console

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")   # ô nhóm điền tay
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
NOTE = "Ô vàng: nhóm điền tay. Cập nhật: python -m gtsrb.report --runs <thư mục run>"
SEEDS = (42, 43, 44)
EXPERIMENTS = {"e1": "configs/e1_small_cnn.yaml", "e2": "configs/e2_resnet18.yaml",
               "e3": "configs/e3_resnet18_no_brightness.yaml", "e4": "configs/e4_resnet18_no_blur.yaml",
               "e5": "configs/e5_resnet18_geo_only.yaml", "e6": "configs/e6_plain18.yaml"}
SHEETS = ("Phân công", "Nhật ký huấn luyện", "Sự cố", "Mô hình")
MANUAL_SHEETS = ("Phân công", "Sự cố")

# (tiêu đề, khóa, độ rộng, điền tay?)
LOG_COLS = [
    ("exp_id", "exp_id", 7, False), ("seed", "seed", 6, False), ("ngày", "date", 11, False),
    ("người chạy", "runner", 14, True), ("mô hình", "model", 10, False), ("trạng thái", "status", 14, False),
    ("epoch", "epochs", 7, False), ("val_macro_f1", "val_macro_f1", 11, False),
    ("test_macro_f1", "test_macro_f1", 11, True), ("params", "params", 11, False),
    ("phút", "minutes", 7, False), ("git_dirty", "git_dirty", 8, False), ("W&B", "wandb_url", 24, False),
    ("ghi chú", "note", 32, True),
]

ASSIGNMENTS = [  # (mã, vai trò, việc, trạng thái ngày 01/12/2026, ghi chú)
    ("A1", "A", "Chia train/val, cache, dataset", "xong", ""),
    ("A2", "A", "SmallCNN, build_model, NETS", "xong", ""),
    ("A3", "A", "train.py, configs E1–E6", "xong", "Bản thêm W&B, sửa resume: chờ review"),
    ("A4", "A", "Tuning E1, chạy E1, E3 (3 seed)", "chưa làm", ""),
    ("A5", "A", "Notebook 00–01, báo cáo ch. 1, 3, 5", "chưa làm", ""),
    ("B1", "B", "ResNet-18, Plain-18, đo gradient (gradflow)", "chờ review", ""),
    ("B2", "B", "Tuning lr × wd cho E2, gắn tag exp-v1", "chưa làm", "Đã có gtsrb.tune --wandb"),
    ("B3", "B", "Chạy E2, E6 (3 seed), notebook 03, báo cáo ch. 2", "chưa làm", ""),
    ("C1", "C", "corruptions.py (làm tối, làm mờ)", "chưa làm", ""),
    ("C2", "C", "evaluate.py (kết quả test, latency)", "chưa làm", ""),
    ("C3", "C", "Chạy E4, E5 (3 seed), Drive chung", "chưa làm", ""),
    ("C4", "C", "Notebook 04–05, Grad-CAM, demo", "chưa làm", ""),
    ("C5", "C", "Slide, báo cáo ch. 4, tài liệu tham khảo", "chưa làm", ""),
]
STATUSES = ["chưa làm", "đang làm", "chờ review", "xong"]

# Sự cố gặp thật ngày 01/12/2026 khi viết và chạy thử code (Windows 11, GTX 1650, torch 2.14, wandb 0.30).
INCIDENTS = [  # (lỗi, nguyên nhân, cách xử lý)
    ("git_dirty luôn = true", "git status tính cả thay đổi ở BTL02/", "Chỉ xét GTSRB/: git status --porcelain -- ."),
    ("--resume cho kết quả khác run chạy liền; sau đó TypeError: RNG state must be a torch.ByteTensor",
     "last.pt không lưu RNG; khi thêm vào thì map_location=cuda đưa RNG lên GPU",
     "Lưu RNG trong last.pt, gọi .cpu() trước khi khôi phục"),
    ("AttributeError: wandb.util.generate_id", "wandb 0.30 đã bỏ hàm này", "Để wandb.init tự sinh id, lưu vào wandb.json"),
    ("UnicodeEncodeError / Logging error khi in tiếng Việt",
     "Windows dùng cp1252 khi chuyển hướng output và khi wandb ghi log",
     "Đặt stdout sang UTF-8; tiêu đề biểu đồ W&B dùng ASCII"),
    ("Grad-CAM lỗi với SmallCNN", "SmallCNN không có net.layers như CONTRACTS", "Thêm layers trỏ tới features"),
    ("Có thể lỗi khi cache tập test trên máy mới", "Không tạo thư mục data/processed/", "Thêm mkdir"),
    ("norm_stats.json lệch ở chữ số thứ 8 khi tạo lại cache", "Sai số float khác nhau giữa các máy",
     "Giữ bản trong Git, không commit bản mới"),
    ("gradflow chạy lại cùng seed ra số khác", "Lấy batch trước khi set_seed", "set_seed trước; chênh còn 2e-6"),
]


# ---------- đọc dữ liệu run ----------

def read_run(run_dir: Path) -> dict | None:
    if not (run_dir / "log.csv").exists() or not (run_dir / "config.yaml").exists():
        return None
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    env = json.loads((run_dir / "env.json").read_text()) if (run_dir / "env.json").exists() else {}
    wb = json.loads((run_dir / "wandb.json").read_text()) if (run_dir / "wandb.json").exists() else {}
    log = pd.read_csv(run_dir / "log.csv")
    total = cfg["train"]["epochs"]
    row = {"exp_id": cfg["name"], "seed": cfg["seed"], "model": cfg["model"]["name"],
           "date": dt.date.fromtimestamp((run_dir / "log.csv").stat().st_ctime), "git_dirty": env.get("git_dirty"),
           "params": env.get("params"), "wandb_url": wb.get("url"), "epochs": f"{len(log)}/{total}",
           "minutes": round(log["sec"].sum() / 60, 1)}
    if len(log):
        row["val_macro_f1"] = float(log["val_macro_f1"].max())
    row["status"] = "smoke (--fast)" if env.get("fast") else ("xong" if len(log) >= total else "dở dang / lỗi")
    return row


def collect_runs(dirs) -> list[dict]:
    rows = []
    for d in map(Path, dirs):
        for run_dir in sorted([d, *d.glob("*")]) if d.exists() else []:
            if run_dir.is_dir() and (r := read_run(run_dir)):
                rows.append(r)
    return rows


def log_rows(runs: list[dict]) -> list[dict]:
    """Run thật + dòng 'chưa chạy' cho mọi ô E1–E6 × seed chưa có run."""
    done = {(r["exp_id"], r["seed"]) for r in runs if r["status"] != "smoke (--fast)"}
    planned = [{"exp_id": e, "seed": s, "status": "chưa chạy", "model": load_config(ROOT / c)["model"]["name"]}
               for e, c in EXPERIMENTS.items() for s in SEEDS if (e, s) not in done]
    return sorted(runs + planned, key=lambda r: (r["exp_id"], r["seed"], r["status"]))


def model_specs() -> list[tuple]:
    import torch
    from gtsrb.models import NETS, build_model

    used_in = {"small_cnn": "E1", "resnet18": "E2–E5", "plain18": "E6"}
    rows = []
    for name in NETS:
        m = build_model(name, mean=[0.0] * 3, std=[1.0] * 3).eval()
        feat = {}

        def hook(mod, inp, out):   # không return gì: hook trả về giá trị khác None sẽ thay output thật
            feat["shape"] = tuple(out.shape[1:])

        m.net.layers[-1].register_forward_hook(hook)
        with torch.no_grad():
            m(torch.rand(1, 3, 64, 64))
        rows.append((name, used_in.get(name, ""), "có" if name == "resnet18" else "không",
                     sum(isinstance(x, torch.nn.Conv2d) for x in m.modules()),
                     sum(p.numel() for p in m.parameters()), None, "×".join(map(str, feat["shape"]))))
    return rows


# ---------- ghi Excel ----------

def write_table(ws, headers, rows, widths=None, start_row=1, manual_cols=()):
    for c, h in enumerate(headers, 1):
        cell = ws.cell(start_row, c, h)
        cell.font, cell.fill = Font(name=FONT, bold=True, color="FFFFFF"), HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        cell.border = BORDER
        if widths:
            ws.column_dimensions[get_column_letter(c)].width = widths[c - 1]
    for r, row in enumerate(rows, start_row + 1):
        for c in range(1, len(headers) + 1):
            cell = ws.cell(r, c, row[c - 1] if c - 1 < len(row) else None)
            cell.font, cell.border = Font(name=FONT), BORDER
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if c in manual_cols:
                cell.fill = INPUT_FILL


def note(ws, row: int, text: str):
    ws.cell(row, 1, text).font = Font(name=FONT, italic=True, color="595959")


def sheet_assign(ws):
    rows = [(code, role, None, task, status, memo) for code, role, task, status, memo in ASSIGNMENTS]
    write_table(ws, ["Mã", "Vai trò", "Họ tên", "Việc", "Trạng thái", "Ghi chú"], rows,
                [6, 8, 18, 44, 12, 34], manual_cols=(3, 5, 6))
    n = len(rows) + 1
    dv = DataValidation(type="list", formula1='"' + ",".join(STATUSES) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{n}")

    top = n + 2   # bảng nhỏ theo thành viên, đặt dưới, chung cột với bảng trên
    summary = [(m, f"=COUNTIF($B$2:$B${n},A{top + i})", None,
                f'=COUNTIFS($B$2:$B${n},A{top + i},$E$2:$E${n},"xong")', None)
               for i, m in enumerate("ABC", 1)]
    write_table(ws, ["Vai trò", "Số việc", "Họ tên", "Đã xong", "Đóng góp"], summary, start_row=top, manual_cols=(3, 5))
    for i in range(1, 4):
        ws.cell(top + i, 5).number_format = "0%"
    ws.cell(top + 4, 4, "Tổng").font = Font(name=FONT, bold=True)
    ws.cell(top + 4, 5, f"=SUM(E{top + 1}:E{top + 3})").number_format = "0%"
    note(ws, top + 6, "Ô vàng: nhóm điền tay. Cột Đóng góp cộng lại phải bằng 100%.")
    ws.freeze_panes = "A2"


def sheet_log(ws, rows, keep: dict):
    values = []
    for r in rows:
        old = keep.get((str(r["exp_id"]), str(r["seed"])), {})
        values.append([old.get(k) if manual and old.get(k) not in (None, "") else r.get(k) for _, k, _, manual in LOG_COLS])
    write_table(ws, [h for h, *_ in LOG_COLS], values, [w for *_, w, _ in LOG_COLS],
                manual_cols=[i for i, (*_, m) in enumerate(LOG_COLS, 1) if m])
    col = {k: i for i, (_, k, *_) in enumerate(LOG_COLS, 1)}
    for r in range(2, len(values) + 2):
        ws.cell(r, col["date"]).number_format = "dd/mm/yyyy"
        ws.cell(r, col["val_macro_f1"]).number_format = ws.cell(r, col["test_macro_f1"]).number_format = "0.0000"
        ws.cell(r, col["params"]).number_format = "#,##0"
        link = ws.cell(r, col["wandb_url"])
        if link.value:
            link.hyperlink, link.value = link.value, "mở run"
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(LOG_COLS))}{len(values) + 1}"
    note(ws, len(values) + 3, NOTE + ". val_macro_f1 là giá trị tốt nhất trên val; "
                                   "test_macro_f1 chỉ điền sau tag exp-v1; smoke (--fast) không phải số liệu thật.")


def sheet_incidents(ws):
    rows = [(i, dt.date(2026, 12, 1), err, cause, fix, "đã xử lý") for i, (err, cause, fix) in enumerate(INCIDENTS, 1)]
    write_table(ws, ["STT", "Ngày", "Lỗi", "Nguyên nhân", "Cách xử lý", "Trạng thái"], rows, [5, 11, 40, 40, 40, 11])
    for r in range(2, len(rows) + 2):
        ws.cell(r, 2).number_format = "dd/mm/yyyy"
    note(ws, len(rows) + 3, "Thêm lỗi mới ở cuối bảng, kể cả run thất bại. Không xóa dòng cũ.")
    ws.freeze_panes = "A2"


def sheet_models(ws):
    rows = model_specs()
    write_table(ws, ["Mô hình", "Thí nghiệm", "Skip connection", "Lớp conv", "Tham số", "FP32 (MB)",
                     "Feature map cuối"], rows, [11, 11, 10, 9, 13, 10, 15])
    for r in range(2, len(rows) + 2):
        ws.cell(r, 5).number_format = "#,##0"
        ws.cell(r, 6, f"=E{r}*4/1024^2").number_format = "0.0"   # 4 byte mỗi tham số FP32
    t = load_config(ROOT / "configs/base.yaml")["train"]
    note(ws, len(rows) + 3, f"Chung: ảnh 64×64, AdamW lr {t['lr']:g}, wd {t['weight_decay']:g}, {t['scheduler']}, "
                            f"{t['epochs']} epoch, batch {t['batch_size']}, AMP; seed {', '.join(map(str, SEEDS))}.")


def build(out: Path, run_dirs) -> Path:
    is_new = not out.exists()
    wb = Workbook() if is_new else load_workbook(out)
    keep = {}
    if "Nhật ký huấn luyện" in wb.sheetnames:  # giữ các ô điền tay của từng run
        old = wb["Nhật ký huấn luyện"]
        key_of = {h: k for h, k, *_ in LOG_COLS}
        heads = [c.value for c in old[1]]
        for row in old.iter_rows(min_row=2, values_only=True):
            d = {key_of.get(h): v for h, v in zip(heads, row)}
            if d.get("exp_id"):
                keep[(str(d["exp_id"]), str(d.get("seed")))] = d

    rows = log_rows(collect_runs(run_dirs))
    builders = {"Phân công": sheet_assign, "Nhật ký huấn luyện": lambda ws: sheet_log(ws, rows, keep),
                "Sự cố": sheet_incidents, "Mô hình": sheet_models}
    for name in SHEETS:
        if name in MANUAL_SHEETS and name in wb.sheetnames:
            continue   # nhóm đã sửa tay, không ghi đè
        if name in wb.sheetnames:
            del wb[name]
        builders[name](wb.create_sheet(name))
    if is_new:
        del wb["Sheet"]
    wb._sheets.sort(key=lambda s: SHEETS.index(s.title) if s.title in SHEETS else len(SHEETS))
    wb.active = 0
    wb.calculation.fullCalcOnLoad = True   # Excel tính lại công thức khi mở
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def main(argv=None):
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["runs"], help="thư mục chứa các run (<name>_s<seed>/)")
    ap.add_argument("--out", default="docs/quan_ly_do_an.xlsx")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out = out if out.is_absolute() else ROOT / out
    runs = [Path(r) if Path(r).is_absolute() else ROOT / r for r in a.runs]
    print(f"Đã ghi {build(out, runs)}")


if __name__ == "__main__":
    main()
