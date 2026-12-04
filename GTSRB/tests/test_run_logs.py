"""train.log + cột train_acc/train_macro_f1 trong log.csv, và script tổng hợp gtsrb.summarize."""
import csv

import pandas as pd
import pytest
import yaml

from gtsrb.summarize import summarize


def _fake_run(root, name, seed, f1s, epochs=None, dirty=False, train_cols=True):
    d = root / f"{name}_s{seed}"
    d.mkdir(parents=True)
    cfg = {"name": name, "seed": seed, "model": {"name": "small_cnn"}, "train": {"epochs": epochs or len(f1s)}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "env.json").write_text(f'{{"git_commit": "abcdef123", "git_dirty": {str(dirty).lower()}, "fast": false}}')
    log = pd.DataFrame({"epoch": range(1, len(f1s) + 1), "train_loss": 1.0, "val_loss": 1.0, "val_acc": 0.9,
                        "val_macro_f1": f1s, "lr": 1e-3, "sec": 60.0})
    if train_cols:
        log["train_acc"], log["train_macro_f1"] = 0.99, 0.98
    log.to_csv(d / "log.csv", index=False)


def test_summarize_picks_best_epoch_and_aggregates_seeds(tmp_path):
    _fake_run(tmp_path, "e1", 42, [0.5, 0.9, 0.8], train_cols=False)   # log cũ (E1 đã chạy) chưa có cột train
    _fake_run(tmp_path, "e1", 43, [0.6, 0.7, 0.7])
    _fake_run(tmp_path, "e2", 42, [0.5], epochs=20)                    # chưa chạy xong: không gộp
    runs, exps = summarize(tmp_path)

    r42 = runs.set_index("run").loc["e1_s42"]
    assert r42["best_epoch"] == 2 and r42["val_macro_f1"] == 0.9 and pd.isna(r42["gap_macro_f1"])
    assert runs.set_index("run").loc["e1_s43", "best_epoch"] == 2           # hòa: lấy epoch đầu tiên, như best.pt
    assert runs.set_index("run").loc["e1_s43", "gap_macro_f1"] == pytest.approx(0.28)
    assert list(exps["exp"]) == ["e1"]
    e1 = exps.iloc[0]
    assert e1["n"] == 2 and e1["seeds"] == "42 43"
    assert e1["val_f1_mean"] == pytest.approx(0.8) and e1["val_f1_std"] == pytest.approx(0.1414214, rel=1e-5)
    assert e1["minutes_mean"] == pytest.approx(3.0) and not e1["any_dirty"]


def test_train_writes_text_log_and_train_metrics(tmp_path):
    pytest.importorskip("torch")
    from gtsrb.train import main
    from test_train_smoke import _config, _fake_data

    _fake_data(tmp_path)
    run = main(["--config", _config(tmp_path), "--seed", "7", "--out_dir", str(tmp_path / "runs")])
    with open(run / "log.csv") as f:
        rows = list(csv.DictReader(f))
    assert all(0.0 <= float(r["train_macro_f1"]) <= 1.0 and 0.0 <= float(r["train_acc"]) <= 1.0 for r in rows)
    text = (run / "train.log").read_text(encoding="utf-8")
    assert "epoch 2/2" in text and "best val_macro_f1" in text


def test_resume_keeps_old_log_header(tmp_path):
    """Run cũ có log.csv 7 cột (trước khi thêm cột train): --resume vẫn ghi đúng 7 cột, file không bị lệch."""
    pytest.importorskip("torch")
    from gtsrb.train import main
    from test_train_smoke import _config, _fake_data

    _fake_data(tmp_path)
    args = ["--config", _config(tmp_path), "--seed", "7", "--out_dir", str(tmp_path / "runs")]
    run = main(args + ["--stop_after", "1"])
    old = pd.read_csv(run / "log.csv").drop(columns=["train_acc", "train_macro_f1"])
    old.to_csv(run / "log.csv", index=False)
    main(args + ["--resume"])
    log = pd.read_csv(run / "log.csv")
    assert list(log.columns) == list(old.columns) and list(log["epoch"]) == [1, 2]


def test_tee_writes_each_line_immediately_without_ansi(tmp_path):
    """Tiến trình bị tắt ngang vẫn còn log: mỗi dòng phải nằm trên đĩa ngay, không đợi đóng file."""
    from gtsrb.utils.console import tee_output

    p = tmp_path / "t.log"
    with tee_output(p):
        print("\x1b[34mwandb\x1b[0m: hi")
        print("epoch 1/10")
        on_disk = p.read_text(encoding="utf-8").splitlines()
    assert on_disk[-2:] == ["wandb: hi", "epoch 1/10"]
