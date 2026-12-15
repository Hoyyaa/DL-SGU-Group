import numpy as np
import torch
from PIL import Image

from gtsrb.data.cache import load_image
from gtsrb.models import build_model
from gtsrb.predict import load_model, main, predict_topk, preprocess


def _fake_run(tmp_path):
    """Checkpoint SmallCNN giả, cùng định dạng best.pt của train.py."""
    torch.manual_seed(0)
    model = build_model("small_cnn", mean=[0.3, 0.3, 0.3], std=[0.2, 0.2, 0.2])
    cfg = {"model": {"name": "small_cnn"}, "data": {"img_size": 64}}
    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": 1, "val_macro_f1": 0.0}, tmp_path / "best.pt")
    return tmp_path


def _fake_image(tmp_path, w=50, h=40):
    rng = np.random.default_rng(0)
    path = tmp_path / "sign.png"
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path)
    return path


def test_preprocess_matches_training_cache(tmp_path):
    path = _fake_image(tmp_path)
    for roi in (None, (5, 4, 30, 25)):
        x = preprocess(path, 64, roi)
        assert x.shape == (1, 3, 64, 64) and x.dtype == torch.float32
        assert 0.0 <= x.min() and x.max() <= 1.0
        # ảnh đưa vào mô hình phải giống hệt ảnh trong cache lúc huấn luyện
        ref = load_image(path, 64, roi)
        assert np.array_equal((x[0].permute(1, 2, 0) * 255).round().byte().numpy(), ref)


def test_preprocess_accepts_pil_and_grayscale(tmp_path):
    img = Image.open(_fake_image(tmp_path)).convert("L")  # ảnh xám vẫn phải ra 3 kênh
    assert preprocess(img).shape == (1, 3, 64, 64)


def test_load_model_restores_train_mean_std(tmp_path):
    model, cfg = load_model(_fake_run(tmp_path))
    assert not model.training
    assert torch.allclose(model.norm.mean, torch.full((1, 3, 1, 1), 0.3))
    assert torch.allclose(model.norm.std, torch.full((1, 3, 1, 1), 0.2))


def test_predict_topk_sorted_probabilities(tmp_path):
    model, _ = load_model(_fake_run(tmp_path))
    top = predict_topk(model, preprocess(_fake_image(tmp_path)), k=5)
    assert len(top) == 5
    probs = [p for _, _, p in top]
    assert probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1 + 1e-6
    assert len({cid for cid, _, _ in top}) == 5
    assert all(0 <= cid < 43 and isinstance(name, str) for cid, name, _ in top)


def test_cli_runs(tmp_path, capsys):
    run, img = _fake_run(tmp_path), _fake_image(tmp_path)
    out = main(["--run", str(run), str(img), "--k", "3", "--device", "cpu"])
    assert len(out[str(img)]) == 3
    assert "1. [" in capsys.readouterr().out


def test_predict_image_applies_same_corruptions_as_rq3(tmp_path):
    from gtsrb.data.corruptions import blur, darken
    from gtsrb.predict import predict_image

    model, _ = load_model(_fake_run(tmp_path))
    path = _fake_image(tmp_path)
    x0, top0 = predict_image(model, path)
    assert torch.equal(x0, preprocess(path)) and len(top0) == 5
    x, top = predict_image(model, path, brightness=0.35, sigma=1.5, k=3)
    assert torch.allclose(x, blur(darken(preprocess(path), 0.35), 1.5)) and len(top) == 3
