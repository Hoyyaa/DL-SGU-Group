"""Vẽ hình minh họa cho slide (presentation/figures/). Chạy trong thư mục GTSRB/, .venv đã kích hoạt:

    python presentation/make_figures.py

Cần: data/raw/Train (ảnh gốc), data/processed/gtsrb64.npz, data/splits/split_manifest.csv,
results/e1_s*/log.csv, results/test_summary.csv, và runs/e1_s44/best.pt (từ Drive) cho hình feature map / dự đoán.
Chỉ dùng ảnh VAL để minh họa; tập test chỉ được đọc qua số liệu đã chấm trong results/.
E1 seed 44 được chọn vì có Macro-F1 val cao nhất trong 3 seed của E1 (0,9455), không theo test.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from gtsrb.analysis import COLOR, INK, INK2, style
from gtsrb.data.cache import load_checked_cache
from gtsrb.data.classes import CLASS_NAMES
from gtsrb.data.corruptions import blur, darken
from gtsrb.models import build_model
from gtsrb.utils.config import ROOT

OUT = ROOT / "presentation" / "figures"
CKPT = ROOT / "runs" / "e1_s44" / "best.pt"
EXAMPLE_CLASS = 14  # Stop: dễ nhận ra với người nghe


def example_index(man: pd.DataFrame) -> int:
    """Ảnh val đầu tiên của lớp Stop có cạnh ROI >= 50 px (đủ lớn để nhìn rõ khi phóng to)."""
    side = np.minimum(man.x2 - man.x1, man.y2 - man.y1)
    ok = (man.split == "val") & (man.label == EXAMPLE_CLASS) & (side >= 50)
    return int(np.flatnonzero(ok.to_numpy())[0])


def fig_pixels(man, x, i):
    """Ảnh gốc + khung ROI -> ảnh 64x64 -> phóng to 6x6 pixel kèm giá trị (R, G, B)."""
    row = man.iloc[i]
    raw = Image.open(ROOT / "data/raw/Train" / row.path).convert("RGB")
    img = x[i]
    r0, c0, n = 26, 26, 6
    patch = img[r0:r0 + n, c0:c0 + n]

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    ax[0].imshow(raw)
    ax[0].add_patch(plt.Rectangle((row.x1, row.y1), row.x2 - row.x1, row.y2 - row.y1, fill=False, ec="#f2a600", lw=2))
    ax[0].set_title(f"Ảnh chụp gốc {raw.width}×{raw.height} px\nkhung vàng = vùng biển báo (ROI)", fontsize=10)
    ax[1].imshow(img)
    ax[1].add_patch(plt.Rectangle((c0 - .5, r0 - .5), n, n, fill=False, ec="#f47230", lw=2))
    ax[1].set_title("Cắt ROI, đổi cỡ về 64×64 px\nkhung cam = vùng phóng to", fontsize=10)
    ax[2].imshow(patch, interpolation="nearest")
    for r in range(n):
        for c in range(n):
            v = patch[r, c]
            ink = "white" if v.mean() < 120 else "black"
            ax[2].text(c, r, f"{v[0]}\n{v[1]}\n{v[2]}", ha="center", va="center", fontsize=6.5, color=ink)
    ax[2].set_title("Phóng to 6×6 pixel: mỗi ô là 3 số (R, G, B)\ntừ 0 (tối) đến 255 (sáng)", fontsize=10)
    for a in ax:
        a.set_xticks([]), a.set_yticks([]), a.grid(False)
    fig.savefig(OUT / "pixels.png")
    plt.close(fig)


def fig_channels(x, i):
    """Một ảnh màu = 3 ma trận 64x64 (đỏ, lục, lam) = 12.288 con số."""
    img = x[i]
    fig, ax = plt.subplots(1, 4, figsize=(11, 3))
    ax[0].imshow(img)
    ax[0].set_title("Ảnh màu 64×64", fontsize=10)
    for k, (name, cmap) in enumerate([("R (đỏ)", "Reds"), ("G (lục)", "Greens"), ("B (lam)", "Blues")]):
        ax[k + 1].imshow(img[..., k], cmap=cmap, vmin=0, vmax=255)
        ax[k + 1].set_title(f"Kênh {name}: 64×64 số", fontsize=10)
    for a in ax:
        a.set_xticks([]), a.set_yticks([]), a.grid(False)
    fig.savefig(OUT / "channels.png")
    plt.close(fig)


# ---------------------------------------------------------------- ảnh sáng, nền trắng cho trình chiếu
_STATS = {}


def image_stats(x):
    """Độ sáng trung bình và độ lệch chuẩn của từng ảnh, tính một lần theo lô (tránh tạo bản float của cả tập)."""
    if "mean" not in _STATS:
        m, s = [], []
        for k in range(0, len(x), 2048):
            b = x[k:k + 2048].reshape(min(2048, len(x) - k), -1).astype(np.float32) / 255
            m.append(b.mean(1)), s.append(b.std(1))
        _STATS["mean"], _STATS["std"] = np.concatenate(m), np.concatenate(s)
    return _STATS["mean"], _STATS["std"]


def sharpness(x):
    """Độ nét thô: trung bình chênh lệch độ sáng giữa hai pixel kề nhau theo chiều ngang."""
    if "sharp" not in _STATS:
        g = [np.abs(np.diff(x[k:k + 2048].astype(np.float32).mean(3), axis=2)).mean((1, 2))
             for k in range(0, len(x), 2048)]
        _STATS["sharp"] = np.concatenate(g)
    return _STATS["sharp"]


def bright_mask(man, x, split="val"):
    """Ảnh sáng vừa, đủ tương phản, biển đủ lớn: dễ nhìn khi chiếu (chỉ để minh họa, không dùng để đánh giá)."""
    mean, std = image_stats(x)
    side = np.minimum(man.x2 - man.x1, man.y2 - man.y1).to_numpy()
    return (man.split.to_numpy() == split) & (mean > 0.35) & (mean < 0.68) & (std > 0.18) & (side >= 40), mean, std


def pick(man, x, classes, split="val"):
    """Với mỗi lớp: ảnh nét nhất trong nhóm ảnh sáng vừa; nếu lớp không có thì lấy ảnh sáng nhất."""
    ok, mean, std = bright_mask(man, x, split)
    sharp = sharpness(x)
    out = []
    for c in classes:
        idx = np.flatnonzero(ok & (man.label.to_numpy() == c))
        if len(idx) == 0:
            idx = np.flatnonzero((man.split.to_numpy() == split) & (man.label.to_numpy() == c))
            out.append(int(idx[np.argmax(mean[idx])]))
        else:
            out.append(int(idx[np.argmax(sharp[idx])]))
    return out


def _off(a):
    a.set_xticks([]), a.set_yticks([]), a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)


def fig_classes(man, x):
    """43 lớp, mỗi lớp một ảnh đại diện sáng rõ (tập train+val gốc)."""
    ok, mean, std = bright_mask(man, x, "train")
    fig, ax = plt.subplots(5, 9, figsize=(10, 6))
    for c, a in enumerate(ax.ravel()):
        _off(a)
        if c >= 43:
            continue
        i = pick(man, x, [c], "train")[0]
        a.imshow(x[i])
        a.set_title(str(c), fontsize=8, color=INK2, pad=2)
    fig.savefig(OUT / "classes_grid.png")
    plt.close(fig)


def fig_roi(man, x):
    """Ảnh gốc kèm khung ROI -> ảnh 64x64 sau khi cắt và đổi cỡ (4 lớp khác nhau)."""
    idx = pick(man, x, [1, 11, 33, 38], "val")
    fig, ax = plt.subplots(2, 4, figsize=(9, 4.6))
    for k, i in enumerate(idx):
        r = man.iloc[i]
        raw = Image.open(ROOT / "data/raw/Train" / r.path).convert("RGB")
        ax[0, k].imshow(raw)
        ax[0, k].add_patch(plt.Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1, fill=False, ec="#f47230", lw=2))
        ax[0, k].set_title(f"ảnh gốc {raw.width}×{raw.height}", fontsize=9)
        ax[1, k].imshow(x[i])
        ax[1, k].set_title("cắt ROI → 64×64", fontsize=9)
        _off(ax[0, k]), _off(ax[1, k])
    fig.savefig(OUT / "roi_examples.png")
    plt.close(fig)


def fig_track(man, x):
    """Một track: các khung hình liên tiếp của cùng một biển gần như trùng nhau."""
    i0 = pick(man, x, [25], "val")[0]
    r = man.iloc[i0]
    idx = np.flatnonzero(((man.label == r.label) & (man.track == r.track)).to_numpy())
    sel = idx[np.linspace(0, len(idx) - 1, 8).astype(int)]
    fig, ax = plt.subplots(1, 8, figsize=(10, 1.6))
    for a, i in zip(ax, sel):
        a.imshow(x[i])
        a.set_title(f"khung {int(man.path[i].split('_')[-1].split('.')[0])}", fontsize=8)
        _off(a)
    fig.savefig(OUT / "track_example.png")
    plt.close(fig)


def fig_split(man):
    """Số ảnh train / val của từng lớp sau khi chia theo track."""
    t = man.groupby(["label", "split"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.bar(t.index, t["train"], color=COLOR["e1"], label=f"train ({t['train'].sum():,} ảnh)".replace(",", "."))
    ax.bar(t.index, t["val"], bottom=t["train"], color="#f2a600", label=f"val ({t['val'].sum():,} ảnh)".replace(",", "."))
    ax.set(xlabel="lớp (0–42)", ylabel="số ảnh", xlim=(-0.8, 42.8))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(OUT / "split_counts.png")
    plt.close(fig)


def _row_images(images, titles, rows_labels, path, size=1.45):
    n_r, n_c = len(images), len(images[0])
    fig, ax = plt.subplots(n_r, n_c, figsize=(n_c * size, n_r * size + 0.4))
    for r in range(n_r):
        for c in range(n_c):
            a = ax[r, c]
            a.imshow(images[r][c])
            _off(a)
            if r == 0:
                a.set_title(titles[c], fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def fig_aug(man, x):
    """Augmentation lúc huấn luyện trên 2 ảnh sáng (giá trị cố định để minh họa, lúc học lấy ngẫu nhiên)."""
    from torchvision.transforms.v2 import functional as F
    idx = pick(man, x, [14, 1], "val")
    ims = []
    for i in idx:
        t = torch.from_numpy(x[i]).permute(2, 0, 1).float() / 255
        row = [t,
               F.affine(t, angle=10.0, translate=[6, -4], scale=1.08, shear=[0.0]),
               (t * 0.5).clamp(0, 1),
               (t * 1.3).clamp(0, 1),
               F.gaussian_blur(t, kernel_size=[11, 11], sigma=[1.5, 1.5])]
        ims.append([v.permute(1, 2, 0).numpy() for v in row])
    _row_images(ims, ["gốc", "xoay 10°, dịch", "sáng ×0,5", "sáng ×1,3", "mờ σ = 1,5"], None, OUT / "aug_examples.png")


def fig_conditions(man, x):
    """Bảy điều kiện chấm điểm (cố định) trên 2 ảnh sáng."""
    idx = pick(man, x, [2, 25], "val")
    ims = []
    for i in idx:
        t = torch.from_numpy(x[i]).permute(2, 0, 1).float().div(255).unsqueeze(0)
        row = [t] + [darken(t, a) for a in (0.70, 0.55, 0.35)] + [blur(t, s) for s in (1.0, 1.5, 2.5)]
        ims.append([v[0].permute(1, 2, 0).numpy() for v in row])
    _row_images(ims, ["gốc", "tối ×0,70", "tối ×0,55", "tối ×0,35", "mờ σ 1,0", "mờ σ 1,5", "mờ σ 2,5"], None,
                OUT / "conditions_examples.png", size=1.3)


def fig_hard(man, x):
    """Các khó khăn có sẵn trong dữ liệu gốc: ảnh tối, ảnh mờ, biển giống nhau."""
    mean, _ = image_stats(x)
    val = man.split.to_numpy() == "val"
    dark = np.flatnonzero(val & (mean < 0.1))
    dark = dark[[0, len(dark) // 2]]
    gx = sharpness(x)
    cand = np.flatnonzero(val & (mean > 0.3) & (gx < np.quantile(gx[val], 0.05)))
    labels = man.label.to_numpy()
    blurry = [cand[0], next(i for i in cand if labels[i] != labels[cand[0]])]  # hai lớp khác nhau
    similar = pick(man, x, [1, 5, 21, 11], "val")
    sel = list(dark) + list(blurry) + similar
    titles = ["tối", "tối", "mờ", "mờ", "30 km/h", "80 km/h", "Double curve", "Right-of-way"]
    fig, ax = plt.subplots(1, 8, figsize=(10, 1.7))
    for a, i, tt in zip(ax, sel, titles):
        a.imshow(x[i])
        a.set_title(tt, fontsize=8)
        _off(a)
    fig.savefig(OUT / "hard_cases.png")
    plt.close(fig)


def fig_curves():
    """Đường học của E1 (3 seed): loss trên train và Macro-F1 trên val theo epoch."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for s, ls in zip([42, 43, 44], ["-", "--", ":"]):
        d = pd.read_csv(ROOT / f"results/e1_s{s}/log.csv")
        ax[0].plot(d.epoch, d.train_loss, ls, color=COLOR["e1"], label=f"seed {s}")
        ax[1].plot(d.epoch, d.val_macro_f1, ls, color=COLOR["e1"], label=f"seed {s}")
    ax[0].set(title="Sai số (loss) trên tập train: càng thấp càng tốt", xlabel="epoch (lượt học hết tập train)")
    ax[1].set(title="Macro-F1 trên tập val: càng cao càng tốt", xlabel="epoch (lượt học hết tập train)", ylim=(0, 1))
    ax[1].legend(loc="lower right")
    fig.savefig(OUT / "e1_curves.png")
    plt.close(fig)


def fig_robust():
    """Macro-F1 test của E1 (trung bình ± độ lệch chuẩn 3 seed) theo mức tối và mức mờ."""
    t = pd.read_csv(ROOT / "results/test_summary.csv")
    t = t[t.exp == "e1"].set_index("cond")
    groups = [("Làm tối (hệ số độ sáng)", ["orig_-", "dark_0.70", "dark_0.55", "dark_0.35"], ["gốc", "×0,70", "×0,55", "×0,35"]),
              ("Làm mờ (Gauss σ)", ["orig_-", "blur_1.0", "blur_1.5", "blur_2.5"], ["gốc", "1,0", "1,5", "2,5"])]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for a, (title, conds, labels) in zip(ax, groups):
        m, s = t.loc[conds, "macro_f1_mean"].to_numpy(), t.loc[conds, "macro_f1_std"].to_numpy()
        a.errorbar(range(4), m, yerr=s, color=COLOR["e1"], marker="o", capsize=3)
        for k, v in enumerate(m):
            a.annotate(f"{v:.3f}".replace(".", ","), (k, v), textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=9, color=INK)
        a.set_xticks(range(4), labels)
        a.set(title=title, ylim=(0.78, 1.0))
    ax[0].set_ylabel("Macro-F1 trên test")
    fig.savefig(OUT / "e1_robust.png")
    plt.close(fig)


def load_e1():
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = build_model("small_cnn")
    model.load_state_dict(ck["model"])
    return model.eval(), ck.get("val_macro_f1")


@torch.no_grad()
def fig_featuremaps(model, x, i):
    """Ảnh đi qua 3 khối conv: mỗi hàng là 6 bản đồ đặc trưng (kênh) có trung bình kích hoạt lớn nhất."""
    t = torch.from_numpy(x[i]).permute(2, 0, 1).float().div(255).unsqueeze(0)
    h = model.norm(t)
    maps = []
    for block in model.net.features:
        h = block(h)
        maps.append(h[0])
    fig, ax = plt.subplots(3, 7, figsize=(11, 5.2))
    for r, m in enumerate(maps):
        ax[r, 0].imshow(x[i])
        ax[r, 0].set_title("ảnh vào" if r == 0 else "", fontsize=9)
        top = m.mean(dim=(1, 2)).argsort(descending=True)[:6]
        for c, k in enumerate(top):
            ax[r, c + 1].imshow(m[k].numpy(), cmap="viridis")
        ax[r, 1].set_title(f"Sau khối {r + 1}: {m.shape[0]} kênh, mỗi kênh {m.shape[1]}×{m.shape[2]}",
                           fontsize=9, loc="left")
    for a in ax.ravel():
        a.set_xticks([]), a.set_yticks([]), a.grid(False)
    fig.savefig(OUT / "e1_featuremaps.png")
    plt.close(fig)


@torch.no_grad()
def fig_predict(model, x, i):
    """Cùng một ảnh val: gốc, tối x0,35, mờ sigma 2,5 -> top-3 xác suất của CNN (E1)."""
    t = torch.from_numpy(x[i]).permute(2, 0, 1).float().div(255).unsqueeze(0)
    variants = [("Ảnh gốc", t), ("Tối ×0,35", darken(t, 0.35)), ("Mờ σ = 2,5", blur(t, 2.5))]
    fig, ax = plt.subplots(2, 3, figsize=(10, 4.6), gridspec_kw={"height_ratios": [1.3, 1]})
    for c, (name, v) in enumerate(variants):
        p = torch.softmax(model(v), dim=1)[0]
        top = p.argsort(descending=True)[:3]
        ax[0, c].imshow(v[0].permute(1, 2, 0).numpy())
        ax[0, c].set_title(name, fontsize=10)
        ax[0, c].set_xticks([]), ax[0, c].set_yticks([]), ax[0, c].grid(False)
        names = [CLASS_NAMES[k] for k in top.tolist()][::-1]
        vals = p[top].numpy()[::-1]
        cols = [COLOR["e1"] if k == EXAMPLE_CLASS else "#bbbbbb" for k in top.tolist()][::-1]
        ax[1, c].barh(names, vals, color=cols)
        for y, v_ in enumerate(vals):
            ax[1, c].text(min(v_ + 0.02, 0.8), y, f"{v_:.0%}", va="center", fontsize=9, color=INK)
        ax[1, c].set_xlim(0, 1)
        ax[1, c].tick_params(axis="y", labelsize=8)
    fig.suptitle("Xanh = lớp đúng (Stop); xám = lớp khác", fontsize=9, color=INK2, y=0.02)
    fig.savefig(OUT / "e1_predict.png")
    plt.close(fig)


def main():
    import sys
    skip_model = "--skip-model" in sys.argv  # chỉ vẽ các hình không cần checkpoint
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(ROOT / "data/splits/split_manifest.csv")
    x, _ = load_checked_cache(man, ROOT / "data/processed/gtsrb64.npz", 64, True)
    i = example_index(man)
    print("ảnh ví dụ:", man.iloc[i].path)
    Image.fromarray(x[i]).resize((256, 256), Image.NEAREST).save(OUT / "example.png")  # ảnh 64x64 phóng to
    fig_pixels(man, x, i)
    fig_channels(x, i)
    fig_classes(man, x)
    fig_roi(man, x)
    fig_track(man, x)
    fig_split(man)
    fig_aug(man, x)
    fig_conditions(man, x)
    fig_hard(man, x)
    fig_curves()
    fig_robust()
    if CKPT.exists() and not skip_model:
        model, f1 = load_e1()
        print("checkpoint E1 s44, val Macro-F1 =", f1)
        fig_featuremaps(model, x, i)
        fig_predict(model, x, i)
    else:
        print("Bỏ qua hình feature map và dự đoán (--skip-model hoặc chưa có runs/e1_s44/best.pt từ Drive).")
    print("đã ghi vào", OUT)


if __name__ == "__main__":
    main()
