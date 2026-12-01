"""Test riêng cho ResNet-18 / Plain-18 (B), bổ sung cho test_contracts.py."""
import pytest

torch = pytest.importorskip("torch")

from gtsrb.models import build_model  # noqa: E402
from gtsrb.models.resnet18 import BasicBlock, ResNet18  # noqa: E402


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_plain18_is_resnet18_without_shortcuts():
    # khác nhau đúng bằng 3 shortcut 1x1 (conv + BN) ở stage 2, 3, 4
    shortcuts = sum(c * 2 * c + 2 * 2 * c for c in (64, 128, 256))
    assert n_params(ResNet18(skip=True)) - n_params(ResNet18(skip=False)) == shortcuts


def test_feature_map_shapes_for_gradcam():
    net = build_model("resnet18", mean=[0.5] * 3, std=[0.2] * 3).net.eval()
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        h = net.stem(x)
        assert h.shape == (2, 64, 32, 32)
        for stage, shape in zip(net.layers, [(64, 32), (128, 16), (256, 8), (512, 4)]):
            h = stage(h)
            assert h.shape[1:] == (shape[0], shape[1], shape[1])
    assert net.layers[-1] is net.layers[3]   # Grad-CAM dùng model.net.layers[-1]


def test_skip_flag_changes_block_output():
    torch.manual_seed(0)
    a, b = BasicBlock(8, 8, skip=True).eval(), BasicBlock(8, 8, skip=False).eval()
    b.load_state_dict(a.state_dict())   # cùng trọng số, chỉ khác phép cộng
    x = torch.rand(1, 8, 6, 6)
    with torch.no_grad():
        assert not torch.allclose(a(x), b(x))
    assert BasicBlock(8, 16, stride=2, skip=False).shortcut is None


@pytest.mark.parametrize("name,shape", [("small_cnn", (128, 8, 8)), ("resnet18", (512, 4, 4)), ("plain18", (512, 4, 4))])
def test_gradcam_layer_for_every_model(name, shape):
    m = build_model(name, mean=[0.5] * 3, std=[0.2] * 3).eval()
    out = {}
    m.net.layers[-1].register_forward_hook(lambda mod, i, o: out.setdefault("a", o))
    with torch.no_grad():
        m(torch.rand(1, 3, 64, 64))
    assert out["a"].shape[1:] == shape
    if name == "small_cnn":   # bí danh layers không làm thêm khóa trong checkpoint
        assert not any(k.startswith("layers.") for k in m.net.state_dict())


@pytest.mark.parametrize("name", ["resnet18", "plain18"])
def test_every_layer_gets_gradient(name):
    m = build_model(name, mean=[0.5] * 3, std=[0.2] * 3)
    m(torch.rand(4, 3, 64, 64)).sum().backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing


def test_gradflow_same_blocks_for_resnet_and_plain(tmp_path):
    from gtsrb.models.gradflow import main as gradflow

    df = gradflow(["--data", "random", "--batches", "2", "--batch_size", "4", "--out", str(tmp_path / "g.csv")])
    r, p = (df[df.model == m].reset_index(drop=True) for m in ("resnet18", "plain18"))
    assert list(r.block) == list(p.block) and r.block.iloc[0] == "net.stem.0" and r.block.iloc[-1] == "net.head.2"
    assert (df.grad_norm > 0).all() and (tmp_path / "g.csv").exists()
