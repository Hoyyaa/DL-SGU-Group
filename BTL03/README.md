# BTL03 – Notebook Deep Learning (PyTorch)

Bộ notebook thực hành Deep Learning, đi từ phân loại Bayes, MLP, CNN, CNN + LSTM đến phân vùng ảnh, phát hiện vật thể và các tiện ích huấn luyện. Code gốc viết bằng Keras/TensorFlow, nay đã chuyển hết sang **PyTorch**. Cấu trúc notebook, siêu tham số và kiến trúc mạng giữ như bản gốc.

## Thư mục

| Thư mục | Nội dung | Dữ liệu |
|---|---|---|
| [Getting started/](Getting%20started/) | Kiểm tra PyTorch/GPU; phân loại Bayes trên Iris | Có sẵn |
| [MLP/](MLP/) | MLP xấp xỉ hàm Gauss 2D; MLP phân loại MNIST | Tự sinh / tự tải |
| [CNN+MLP/](CNN+MLP/) | CNN cho MNIST, giới tính (WIKI), cảm xúc (FER2013) | MNIST tự tải; WIKI, FER2013 cần chuẩn bị |
| [CNN + LSTM/](CNN%20+%20LSTM/) | CNN + LSTM đếm chữ số MNIST trong một chuỗi ảnh | Tự tải |
| [Others/](Others/) | SegNet phân vùng bàn tay; phát hiện ô tô bằng heatmap | Cần chuẩn bị |
| [Training Utilities/](Training%20Utilities/) | Checkpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard, data augmentation | WIKI, FER2013 |

Mỗi thư mục có README riêng ghi rõ từng notebook, dữ liệu cần có và các lưu ý.

## Cài đặt

```bash
pip install torch torchvision numpy matplotlib scikit-learn scipy seaborn scikit-image
pip install tensorboard        # tuỳ chọn, cho notebook Training Utilities
```

- Notebook tự dùng GPU nếu có: `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`.
- Metadata của notebook vẫn ghi kernel Python 3.5 cũ. Khi mở, hãy chọn lại kernel Python đã cài các gói trên.
- Luôn mở và chạy notebook **từ chính thư mục chứa nó**, vì mọi đường dẫn dữ liệu đều là đường dẫn tương đối.

## Dữ liệu

Các link Google Drive trong notebook là link gốc của bài giảng, một số đã hỏng.

| Bộ dữ liệu | Cách lấy |
|---|---|
| MNIST | Tự tải qua `torchvision` vào `./data/` khi chạy notebook |
| Iris | Có sẵn trong `scikit-learn` |
| FER2013 | Chạy `python prepare_fer2013_csv.py` (cần dữ liệu FER2013 của BTL02, xem bên dưới) |
| WIKI (giới tính) | 4 file `64_64_*_onehot.npy`, đặt cạnh notebook |
| Ảnh độ sâu bàn tay | `Others/data/segnet/` |
| Ảnh ô tô | `Others/data_car/obj_detection/` |

**FER2013:** [prepare_fer2013_csv.py](prepare_fer2013_csv.py) đọc `../BTL02/Fer2013/data/processed/fer2013_raw.npz` và tạo `fer2013_training_onehot.csv` (28.709 dòng) cùng `fer2013_publictest_onehot.csv` (3.589 dòng) trong `CNN+MLP/` và `Training Utilities/`. Nếu chưa có file `.npz`, hãy tải dữ liệu theo `BTL02/Fer2013/data/README.md` trước.

> ⚠️ Không commit dữ liệu (`.csv`, `.npy`, ảnh) và checkpoint (`.pt`) lên Git. File FER2013 train nặng khoảng 240 MB, vượt giới hạn 100 MB của GitHub.

## Ghi chú về việc chuyển Keras → PyTorch

- `model.fit` được thay bằng hàm `fit()` tự viết, trả về `history` với các khoá `loss`, `acc`, `val_loss`, `val_acc`, nên code vẽ biểu đồ cũ vẫn dùng được.
- Model trả về logits và dùng `nn.CrossEntropyLoss` (softmax nằm sẵn trong hàm loss). Softmax chỉ được áp dụng khi dự đoán.
- Ảnh được đổi từ NHWC (Keras) sang NCHW (PyTorch); nhãn one-hot được đổi thành chỉ số lớp.
- Trọng số khởi tạo theo kiểu Keras (`glorot_uniform`, bias bằng 0) qua hàm `keras_init`. Dùng khởi tạo mặc định của PyTorch thì mạng học chậm hơn hẳn với cùng SGD lr=0.01.
- Thời gian huấn luyện ghi trong markdown được đo trên bản Keras gốc.
