import pytest

pytest.importorskip("torch")

from gtsrb.tune import main  # noqa: E402
from test_train_smoke import _config, _fake_data  # noqa: E402


def test_grid_runs_and_ranks_by_val_f1(tmp_path):
    _fake_data(tmp_path)
    args = ["--config", _config(tmp_path), "--seed", "3", "--epochs", "1", "--out_dir", str(tmp_path / "tune"),
            "--lrs", "1e-3", "3e-4", "--wds", "1e-4"]
    df = main(args)
    assert len(df) == 2 and df["val_macro_f1"].is_monotonic_decreasing
    assert (tmp_path / "tune" / "tune_t1_s3.csv").exists()
    assert (tmp_path / "tune" / "t1_lr0.001_wd0.0001_s3" / "best.pt").exists()
    main(args)   # chạy lại: các ô đã xong được bỏ qua, không báo lỗi ghi đè


def test_grid_cells_share_one_wandb_group(tmp_path):
    import yaml
    from gtsrb.tune import grid_configs

    cfgs = [yaml.safe_load(p.read_text()) for *_, p in
            grid_configs(tmp_path / "e.yaml", "e2", [1e-3, 3e-4], [1e-4], 1, tmp_path, "tune_e2_s42")]
    assert {c["wandb"]["group"] for c in cfgs} == {"tune_e2_s42"} and cfgs[0]["wandb"]["job_type"] == "tune"
