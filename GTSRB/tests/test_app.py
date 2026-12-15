"""App Streamlit chạy được và nạp checkpoint (bỏ qua nếu chưa cài streamlit)."""
from pathlib import Path

import pytest
import torch

from gtsrb.models import build_model

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_app_loads_models_without_error(tmp_path, monkeypatch):
    for run, name in (("e2_s43", "resnet18"), ("e1_s44", "small_cnn")):
        (tmp_path / run).mkdir()
        model = build_model(name, mean=[0.3] * 3, std=[0.2] * 3)
        cfg = {"model": {"name": name}, "data": {"img_size": 64}}
        torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": 1, "val_macro_f1": 0.0},
                   tmp_path / run / "best.pt")
    monkeypatch.setenv("GTSRB_RUNS_DIR", str(tmp_path))
    monkeypatch.delenv("GTSRB_HF_REPO", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert not at.sidebar.error  # cả hai mô hình mặc định đều nạp được
    assert at.info  # chưa tải ảnh: hiện hướng dẫn cắt sát biển
