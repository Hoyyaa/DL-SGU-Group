"""gtsrb.analysis: đọc đúng log và kết quả test đã có trong results/ (dữ liệu thật trong Git)."""
import pytest

from gtsrb.analysis import COLOR, CONDITIONS, EXPS, LABEL, MARKER, RES, SEEDS, load_eval, load_logs

need_results = pytest.mark.skipif(not (RES / "eval" / "e6_s44.csv").exists(), reason="chưa có results/eval")


def test_style_tables_cover_every_experiment():
    for table in (LABEL, COLOR, MARKER):
        assert set(table) == set(EXPS)
    assert len(set(COLOR.values())) == len(EXPS)


def test_load_logs_has_20_epochs_per_run():
    logs = load_logs()
    assert logs.groupby(["exp", "seed"]).epoch.apply(list).map(lambda e: e == list(range(1, 21))).all()
    assert len(logs) == len(EXPS) * len(SEEDS) * 20


@need_results
def test_load_eval_has_7_conditions_per_run():
    ev = load_eval()
    assert len(ev) == len(EXPS) * len(SEEDS) * 7
    assert set(ev["cond"]) == set(CONDITIONS)
    assert ev["macro_f1"].between(0, 1).all()
