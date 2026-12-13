"""Demo Streamlit: nhận diện biển báo GTSRB từ ảnh tải lên, có thử làm tối / làm mờ.

Chạy trên máy (trong thư mục GTSRB/, .venv đã kích hoạt):
    streamlit run app/streamlit_app.py

Checkpoint lấy từ runs/<run>/best.pt nếu có trên máy; nếu không, tải từ Hugging Face Hub
(repo đặt bằng biến môi trường GTSRB_HF_REPO, trên Streamlit Cloud đặt trong Secrets). Xem README.
Chỉ để minh họa: không dùng tập test, không dùng để chọn mô hình hay báo cáo số liệu.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

GTSRB_DIR = Path(__file__).resolve().parents[1]
if str(GTSRB_DIR / "src") not in sys.path:  # Streamlit Cloud không chạy pip install -e .
    sys.path.insert(0, str(GTSRB_DIR / "src"))

from gtsrb.predict import load_model, predict_image  # noqa: E402

# Mỗi thí nghiệm lấy seed có val Macro-F1 cao nhất (đọc từ best.pt), không nhìn tập test.
MODELS = {
    "ResNet-18 (E2)": "e2_s43",
    "SmallCNN (E1)": "e1_s44",
    "Plain-18, không skip (E6)": "e6_s44",
}
RUNS_DIR = Path(os.environ.get("GTSRB_RUNS_DIR", GTSRB_DIR / "runs"))
HF_REPO = os.environ.get("GTSRB_HF_REPO", "")


def find_run_dir(run: str):
    """Thư mục chứa best.pt: ưu tiên runs/ trên máy, sau đó tải từ Hugging Face Hub. Không có thì None."""
    local = RUNS_DIR / run
    if (local / "best.pt").exists():
        return local
    if not HF_REPO:
        return None
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(HF_REPO, f"{run}/best.pt")).parent


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_model(run: str):
    run_dir = find_run_dir(run)
    if run_dir is None:
        return None
    model, cfg = load_model(run_dir, "cpu")
    return model, cfg


def to_pil(x, size: int = 256) -> Image.Image:
    """Tensor (1,3,H,W) trong [0,1] -> ảnh PIL phóng to (NEAREST để thấy rõ từng pixel 64x64)."""
    arr = (x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(arr).resize((size, size), Image.NEAREST)


st.set_page_config(page_title="Nhận diện biển báo GTSRB", page_icon="🚦", layout="wide")
st.title("Nhận diện biển báo giao thông (GTSRB)")
st.caption("Đồ án Học sâu, nhóm 10, Đại học Sài Gòn. Mô hình học trên 43 loại biển báo của Đức. "
           "Chỉ dùng để minh họa, không dùng cho xe thật.")

with st.sidebar:
    st.header("Mô hình")
    chosen = st.multiselect("Chọn một hoặc nhiều mô hình để so sánh", list(MODELS), default=list(MODELS)[:2])
    models = {}
    for name in chosen:
        loaded = get_model(MODELS[name])
        if loaded is None:
            st.error(f"Không tìm thấy checkpoint của {name} ({MODELS[name]}). "
                     "Đặt GTSRB_HF_REPO hoặc chép runs/ về máy.")
            continue
        models[name] = loaded
        st.caption(f"{name}: run {MODELS[name]}")

    st.header("Điều kiện ảnh")
    brightness = st.slider("Độ sáng (1.0 = giữ nguyên)", 0.20, 1.00, 1.00, 0.05,
                           help="Các mức dùng khi chấm độ bền: 0.70, 0.55, 0.35")
    sigma = st.slider("Độ mờ σ (0 = không mờ)", 0.0, 3.0, 0.0, 0.1,
                      help="Các mức dùng khi chấm độ bền: 1.0, 1.5, 2.5")
    k = st.slider("Số lớp hiển thị (top-k)", 1, 10, 5)

uploaded = st.file_uploader("Tải ảnh biển báo lên (JPG, PNG, PPM)", type=["jpg", "jpeg", "png", "ppm"])
if uploaded is None:
    st.info("Mô hình được huấn luyện trên ảnh đã cắt sát biển báo. Ảnh chụp cả con đường "
            "sẽ cho kết quả kém; hãy cắt sát biển trước hoặc dùng mục **Cắt vùng biển báo** bên dưới.")
    st.stop()
if not models:
    st.warning("Chưa có mô hình nào được nạp. Chọn mô hình ở thanh bên trái.")
    st.stop()

img = Image.open(uploaded).convert("RGB")
with st.expander("Cắt vùng biển báo", expanded=False):
    x1, x2 = st.slider("Chiều ngang (pixel)", 0, img.width - 1, (0, img.width - 1))
    y1, y2 = st.slider("Chiều dọc (pixel)", 0, img.height - 1, (0, img.height - 1))
roi = None if (x1, y1, x2, y2) == (0, 0, img.width - 1, img.height - 1) else (x1, y1, x2, y2)

left, right = st.columns([1, 2])
results = {}
for name, (model, cfg) in models.items():
    x, top = predict_image(model, img, cfg["data"]["img_size"], roi, brightness, sigma, k)
    results[name] = top

with left:
    st.image(img.crop((x1, y1, x2 + 1, y2 + 1)), caption="Ảnh gốc (đã cắt)", width="stretch")
    st.image(to_pil(x), caption="Ảnh mô hình nhìn thấy (64×64, sau làm tối / làm mờ)")

with right:
    for name, top in results.items():
        st.subheader(name)
        cid, cname, p = top[0]
        st.markdown(f"**[{cid}] {cname}**: {p:.1%}")
        if p < 0.5:
            st.warning("Mô hình không chắc chắn. Ảnh có thể chưa cắt sát, quá tối/mờ, "
                       "hoặc không thuộc 43 loại biển báo GTSRB.")
        df = pd.DataFrame(top, columns=["Mã lớp", "Tên biển báo", "Xác suất"])
        df.index = range(1, len(df) + 1)
        st.dataframe(df, width="stretch", column_config={
            "Xác suất": st.column_config.ProgressColumn("Xác suất", min_value=0.0, max_value=1.0, format="percent"),
        })
    if len({top[0][0] for top in results.values()}) > 1:
        st.info("Các mô hình dự đoán khác nhau cho ảnh này.")
