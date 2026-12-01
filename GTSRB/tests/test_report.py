import pytest

pytest.importorskip("torch")
openpyxl = pytest.importorskip("openpyxl")

from gtsrb.report import build  # noqa: E402
from gtsrb.train import main as train_main  # noqa: E402
from test_train_smoke import _config, _fake_data  # noqa: E402


def _rows(ws):
    heads = [c.value for c in ws[1]]
    return [dict(zip(heads, r)) for r in ws.iter_rows(min_row=2, values_only=True)]


def test_report_reads_runs_and_keeps_manual_cells(tmp_path):
    _fake_data(tmp_path)
    train_main(["--config", _config(tmp_path), "--seed", "7", "--out_dir", str(tmp_path / "runs")])
    out = tmp_path / "ql.xlsx"
    build(out, [tmp_path / "runs"])

    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["Phân công", "Nhật ký huấn luyện", "Sự cố", "Mô hình"]
    log = _rows(wb["Nhật ký huấn luyện"])
    run = next(r for r in log if r["exp_id"] == "t1")
    assert run["seed"] == 7 and run["trạng thái"] == "xong" and run["epoch"] == "2/2"
    assert sum(r["trạng thái"] == "chưa chạy" for r in log) == 18     # E1-E6 × 3 seed
    models = {r["Mô hình"]: r for r in _rows(wb["Mô hình"]) if r["Mô hình"] in ("small_cnn", "resnet18", "plain18")}
    assert models["small_cnn"]["Tham số"] == 99019 and models["resnet18"]["Feature map cuối"] == "512×4×4"

    # nhóm điền tay rồi tạo lại file: ô điền tay và sheet thủ công được giữ
    ws = wb["Nhật ký huấn luyện"]
    heads = [c.value for c in ws[1]]
    r = 2 + log.index(run)
    ws.cell(r, heads.index("người chạy") + 1, "Người X")
    wb["Phân công"]["C2"] = "Tên A"
    wb.save(out)
    build(out, [tmp_path / "runs"])
    wb = openpyxl.load_workbook(out)
    assert next(x for x in _rows(wb["Nhật ký huấn luyện"]) if x["exp_id"] == "t1")["người chạy"] == "Người X"
    assert wb["Phân công"]["C2"].value == "Tên A"
