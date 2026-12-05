"""corruptions.py (C1) và evaluate.py (C2): chạy trên dữ liệu giả, không cần GTSRB thật."""
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from gtsrb.data.corruptions import CONDITIONS, apply_condition, blur, darken, level_str  # noqa: E402


def test_darken_lowers_mean_and_stays_in_range():
    x = torch.rand(4, 3, 64, 64)
    prev = x.mean()
    for f in CONDITIONS["dark"]:          # mức càng thấp càng tối
        y = darken(x, f)
        assert y.mean() < prev and 0 <= y.min() and y.max() <= 1
        prev = y.mean()


def test_blur_lowers_variance_more_with_larger_sigma():
    x = torch.rand(4, 3, 64, 64)
    prev = x.var()
    for s in CONDITIONS["blur"]:
        y = blur(x, s)
        assert y.shape == x.shape and y.var() < prev and 0 <= y.min() and y.max() <= 1
        prev = y.var()


def test_apply_condition_accepts_string_level_and_rejects_unknown():
    x = torch.rand(2, 3, 64, 64)
    assert torch.allclose(apply_condition(x, "dark", "0.70"), darken(x, 0.70))
    with pytest.raises(ValueError):
        apply_condition(x, "fog", 1)


def test_level_strings_match_contract():
    got = [level_str(c, lv) for c, levels in CONDITIONS.items() for lv in levels]
    assert got == ["-", "0.70", "0.55", "0.35", "1.0", "1.5", "2.5"]


def _trained_run_with_test_cache(tmp_path, fast=False):
    from gtsrb.train import main as train
    from test_train_smoke import _config, _fake_data

    _fake_data(tmp_path)
    rng = np.random.default_rng(1)   # cache test: cùng chỗ với cache train, đuôi _test.npz
    np.savez(tmp_path / "c_test.npz", x=rng.integers(0, 256, (20, 64, 64, 3), dtype=np.uint8),
             y=np.arange(20) % 4, paths=np.array([f"{i}.png" for i in range(20)]), size=64, use_roi=True)
    args = ["--config", _config(tmp_path), "--seed", "7", "--out_dir", str(tmp_path / "runs")]
    return train(args + (["--fast"] if fast else []))


def test_evaluate_writes_contract_csvs(tmp_path):
    from gtsrb.evaluate import EFF_COLS, EVAL_COLS, main

    run = _trained_run_with_test_cache(tmp_path)
    out = tmp_path / "results"
    main(["--run", str(run), "--out", str(out), "--cpu"])
    main(["--run", str(run), "--out", str(out), "--cpu"])           # chạy lại: không nhân đôi dòng

    df = pd.read_csv(out / "eval" / "t1_s7.csv", dtype={"level": str})
    assert list(df.columns) == EVAL_COLS and len(df) == 7
    assert list(df["level"]) == ["-", "0.70", "0.55", "0.35", "1.0", "1.5", "2.5"]
    assert df["macro_f1"].between(0, 1).all() and df["acc"].between(0, 1).all()

    eff = pd.read_csv(out / "efficiency.csv")
    assert list(eff.columns) == EFF_COLS and len(eff) == 1
    assert eff.loc[0, "params"] == json.loads((run / "env.json").read_text())["params"]
    assert eff.loc[0, "latency_ms"] > 0 and eff.loc[0, "device"] == "cpu"

    with np.load(out / "eval" / "preds" / "t1_s7.npz") as z:      # dự đoán từng ảnh cho gtsrb.compare
        assert sorted(z.files) == sorted(["y", "orig_-", "dark_0.70", "dark_0.55", "dark_0.35",
                                          "blur_1.0", "blur_1.5", "blur_2.5"])
        assert len(z["orig_-"]) == len(z["y"]) == 20
        acc = (z["orig_-"] == z["y"]).mean()
    assert np.isclose(acc, df.loc[0, "acc"], atol=1e-5)


def test_evaluate_refuses_fast_run(tmp_path):
    from gtsrb.evaluate import main

    run = _trained_run_with_test_cache(tmp_path, fast=True)
    with pytest.raises(SystemExit):
        main(["--run", str(run), "--out", str(tmp_path / "results"), "--cpu"])
