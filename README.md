# DL-SGU-Group

Kho bài tập và đồ án môn **Học sâu** của nhóm (Trường Đại học Sài Gòn). Mỗi thư mục cấp một là một bài độc lập,
có code, cấu hình, kết quả và README riêng. Toàn bộ viết bằng **PyTorch**.

| Thư mục | Nội dung | Dạng | README chi tiết |
| --- | --- | --- | --- |
| [Week2/](Week2/) | Dự đoán giá nhà (Kaggle House Prices) theo CRISP-DM: Ridge, ElasticNet, cây, MLP, đánh giá K-fold | script + notebook | (trong docstring của `house_price_train.py`) |
| [BTL02/Fer2013/](BTL02/Fer2013/) | CNN nhận diện cảm xúc khuôn mặt FER2013 (7 lớp), 5 thí nghiệm E1–E5, trực quan hóa và Grad-CAM | package `fer` | [BTL02/Fer2013/README.md](BTL02/Fer2013/README.md) |
| [BTL03/](BTL03/) | Bộ notebook thực hành chuyển từ Keras sang PyTorch: Bayes, MLP, CNN, CNN + LSTM, SegNet, phát hiện ô tô, tiện ích huấn luyện | notebook | [BTL03/README.md](BTL03/README.md) |
| [GTSRB/](GTSRB/) | Đồ án cuối kỳ: phân loại biển báo GTSRB (43 lớp), SmallCNN vs ResNet-18 vs Plain-18, augmentation độ sáng / làm mờ, app demo Streamlit | package `gtsrb` | [GTSRB/README.md](GTSRB/README.md) |

## Tóm tắt từng bài

### Week2 – House Prices

- [house_price_train.py](Week2/house_price_train.py): quy trình tái lập được (seed 42, KFold 5 lần), so sánh mô hình
  tuyến tính, cây và MLP trên `log1p(SalePrice)`; ra `submission.csv`, `model_comparison.csv`, `oof_predictions.csv`, hình EDA.
- [house_price.ipynb](Week2/house_price.ipynb): bản notebook có giải thích.
- Cần tự đặt `train.csv`, `test.csv` của Kaggle vào `Week2/` (không có trong Git).

```bash
cd Week2
pip install -r requirements.txt
python house_price_train.py
```

### BTL02 – FER2013

Dịch luồng của báo cáo mẫu (Keras) sang PyTorch, thêm nhiều thí nghiệm, trực quan hóa lớp conv cuối và phân tích
đúng/sai. Kết quả (seed 42, tập test PrivateTest) trong [results/summary.md](BTL02/Fer2013/results/summary.md):

| Thí nghiệm | Mô hình | test acc | test Macro-F1 |
| --- | --- | --- | --- |
| E1 | small | 0,6085 | 0,5517 |
| E2 | medium | 0,6160 | 0,5189 |
| E3 | medium01, lr cố định (không scheduler) | 0,6052 | 0,5078 |
| E4 | large | **0,6562** | **0,6124** |
| E5 | large + BatchNorm | 0,6456 | 0,5459 |

### BTL03 – Notebook thực hành

Sáu nhóm notebook, mỗi thư mục có README riêng. [prepare_fer2013_csv.py](BTL03/prepare_fer2013_csv.py) tạo file CSV
FER2013 từ dữ liệu đã xử lý của BTL02. Dữ liệu SegNet và ảnh ô tô đã có sẵn trong `BTL03/Others/`.

### GTSRB – Đồ án cuối kỳ

Ba câu hỏi nghiên cứu ([docs/RQ.md](GTSRB/docs/RQ.md)), chỉ số chính là Macro-F1 trung bình 3 seed (42, 43, 44),
18 run E1–E6. Kết luận trên tập test ([results/rq_compare.csv](GTSRB/results/rq_compare.csv)):

| RQ | So sánh | Test Macro-F1 | Kết luận |
| --- | --- | --- | --- |
| RQ1: mô hình sâu hơn có tốt hơn? | ResNet-18 (E2) vs SmallCNN (E1) | 0,9761 vs 0,9420 | ủng hộ |
| RQ2: skip connection có giúp? | ResNet-18 (E2) vs Plain-18 (E6) | 0,9761 vs 0,9711 | chưa đủ chứng cứ |
| RQ3a: aug độ sáng giúp với ảnh tối? | E2 vs bỏ aug độ sáng (E3), ảnh tối | 0,9753 vs 0,9667 | ủng hộ |
| RQ3b: aug làm mờ giúp với ảnh mờ? | E2 vs bỏ aug làm mờ (E4), ảnh mờ | 0,9681 vs 0,9567 | chưa đủ chứng cứ |

Ngoài code còn có: notebook phân tích ([notebooks/](GTSRB/notebooks/)), báo cáo [report.pdf](GTSRB/report.pdf),
slide Beamer ([presentation/](GTSRB/presentation/)), app demo [app/streamlit_app.py](GTSRB/app/streamlit_app.py)
và lệnh dự đoán ảnh bất kỳ `python -m gtsrb.predict`. Dữ liệu đã xử lý và checkpoint nằm trên Google Drive
(link và cách đặt file xem [GTSRB/README.md](GTSRB/README.md)).

## Cài đặt

Yêu cầu Python 3.11. Mỗi bài có `requirements.txt` riêng; **nên dùng một môi trường ảo cho mỗi bài**.

```bash
# ví dụ với GTSRB
cd GTSRB
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

BTL02 và GTSRB đều cài dạng editable (`pip install -e .`). Đừng cài cả hai vào cùng một môi trường: BTL02 còn
các package cũ ở cấp cao nhất (`data`, `utils`, `models`...) nên có thể bị import nhầm khi chạy code GTSRB.

## Quy ước

- Không commit dữ liệu thô, cache `.npz`, checkpoint `.pt`/`.joblib` hay file submission (xem [.gitignore](.gitignore)
  và `.gitignore` của từng bài). Dữ liệu lớn để trên Google Drive / Hugging Face.
- Mỗi tính năng làm trên nhánh riêng (`feat/...`) rồi mở pull request vào `main`.
- Chạy code từ đúng thư mục của bài (`BTL02/Fer2013/`, `GTSRB/`...), vì đường dẫn cấu hình và dữ liệu là tương đối.
- Không dùng tập test để chọn siêu tham số hay checkpoint; chỉ dùng tập val.
