"""wandb: thống kê gradient đúng, và train.py --wandb chạy được ở chế độ offline (không cần mạng/tài khoản)."""
import json
import math

import pytest

torch = pytest.importorskip("torch")

from gtsrb.models import build_model  # noqa: E402
from gtsrb.utils.tracking import block_name, grad_stats  # noqa: E402
from test_train_smoke import _config, _fake_data  # noqa: E402


def test_block_name_groups_by_block():
    assert block_name("net.layers.2.1.conv1.weight") == "net.layers.2.1"
    assert block_name("net.layers.1.0.shortcut.0.weight") == "net.layers.1.0"
    assert block_name("net.stem.0.weight") == "net.stem.0"
    assert block_name("net.head.2.bias") == "net.head.2"


def test_grad_stats_matches_global_norm():
    m = build_model("small_cnn", mean=[0.5] * 3, std=[0.2] * 3)
    m(torch.rand(2, 3, 64, 64)).sum().backward()
    s = grad_stats(m)
    expected = math.sqrt(sum(p.grad.pow(2).sum().item() for p in m.parameters()))
    assert s["grad/global_norm"] == pytest.approx(expected, rel=1e-5)
    blocks = [k for k in s if k.startswith("grad_norm/")]
    assert math.sqrt(sum(s[k] ** 2 for k in blocks)) == pytest.approx(expected, rel=1e-5)
    assert all(f"weight_norm/{k.split('/', 1)[1]}" in s for k in blocks)


def test_train_with_wandb_offline(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    from gtsrb.train import main

    _fake_data(tmp_path)
    args = ["--config", _config(tmp_path), "--seed", "7", "--out_dir", str(tmp_path / "runs"), "--wandb"]
    run = main(args + ["--stop_after", "1"])
    first_id = json.loads((run / "wandb.json").read_text())["id"]
    assert list((run / "wandb").glob("offline-run-*"))
    main(args + ["--resume"])
    assert json.loads((run / "wandb.json").read_text())["id"] == first_id   # resume ghi tiếp vào run cũ
