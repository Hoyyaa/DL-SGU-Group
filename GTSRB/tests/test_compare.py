"""compare.py: Macro-F1 có trọng số khớp sklearn, và quy tắc kết luận RQ trên dữ liệu giả."""
import numpy as np
from sklearn.metrics import f1_score

from gtsrb.compare import COLS, compare, macro_f1, main, metric_keys


def test_macro_f1_matches_sklearn_and_weights_equal_repetition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 43, 500)
    p = np.where(rng.random(500) < 0.8, y, rng.integers(0, 43, 500))
    assert np.isclose(macro_f1(y, p), f1_score(y, p, average="macro", zero_division=0))
    idx = rng.integers(0, 500, 500)                       # lấy lại mẫu = trọng số theo số lần xuất hiện
    w = np.bincount(idx, minlength=500).astype(float)
    assert np.isclose(macro_f1(y, p, w), f1_score(y[idx], p[idx], average="macro", zero_division=0))


def test_metric_keys():
    assert metric_keys("orig") == ["orig_-"]
    assert metric_keys("dark") == ["dark_0.70", "dark_0.55", "dark_0.35"]
    assert metric_keys("blur") == ["blur_1.0", "blur_1.5", "blur_2.5"]


def _runs(y, err, seed):
    """3 seed, mỗi seed sai ngẫu nhiên khoảng tỉ lệ err ở mọi điều kiện."""
    rng = np.random.default_rng(seed)
    keys = metric_keys("orig") + metric_keys("dark") + metric_keys("blur")
    out = []
    for _ in range(3):
        r = {"y": y}
        for k in keys:
            r[k] = np.where(rng.random(len(y)) < err, (y + 1) % 43, y)
        out.append(r)
    return out


def test_verdicts():
    y = np.arange(3000) % 43
    good, bad = _runs(y, 0.02, 1), _runs(y, 0.10, 2)
    assert compare(good, bad, "orig", n_boot=200)["verdict"] == "ủng hộ"
    assert compare(bad, good, "dark", n_boot=200)["verdict"] == "ngược giả thuyết"
    same = compare(good, _runs(y, 0.02, 3), "blur", n_boot=200)       # khác nhau chỉ do ngẫu nhiên
    assert same["verdict"] == "chưa đủ chứng cứ" and same["ci_lo"] < 0 < same["ci_hi"]


def test_main_writes_csv_and_skips_missing(tmp_path):
    y = np.arange(500) % 43
    d = tmp_path / "preds"
    d.mkdir()
    for e, err, rs in [("e2", 0.02, 1), ("e1", 0.2, 2)]:   # chỉ có e1, e2: RQ khác bị bỏ qua
        for s, r in zip([42, 43, 44], _runs(y, err, rs)):
            np.savez(d / f"{e}_s{s}.npz", **{k: v.astype(np.int16) for k, v in r.items()})
    df = main(["--preds", str(d), "--out", str(tmp_path / "rq.csv"), "--n_boot", "100"])
    assert list(df.columns) == COLS and list(df["rq"]) == ["RQ1"] and df.loc[0, "verdict"] == "ủng hộ"
    assert (tmp_path / "rq.csv").exists()
