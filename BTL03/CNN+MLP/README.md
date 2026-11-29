# CNN + MLP

Mạng tích chập (CNN) trích đặc trưng, theo sau là các lớp fully-connected (MLP) để phân loại.

| Notebook | Bài toán | Đầu vào → Đầu ra |
|---|---|---|
| [1_MNIST_CNN.ipynb](1_MNIST_CNN.ipynb) | Nhận dạng chữ số viết tay | Ảnh xám 28×28 → 10 lớp (0–9) |
| [2_Human_Gender_CNN.ipynb](2_Human_Gender_CNN.ipynb) | Phân loại giới tính (tập WIKI) | Ảnh xám 64×64 → 2 lớp (nữ / nam) |
| [3_Emotion_Reg_CNN.ipynb](3_Emotion_Reg_CNN.ipynb) | Nhận diện cảm xúc khuôn mặt (FER2013) | Ảnh xám 48×48 → 7 cảm xúc |

`1_MNIST_CNN` còn có phần trích đặc trưng ở `fc2` và `pool3` (forward hook), giảm chiều bằng PCA và vẽ confusion matrix bằng seaborn.

## Dữ liệu

| Notebook | Cần có | Cách lấy |
|---|---|---|
| 1_MNIST_CNN | MNIST | Tự tải về `./data/` khi chạy |
| 2_Human_Gender_CNN | `64_64_11938_4098_train_x_onehot.npy`, `64_64_11938_4098_train_y_onehot.npy`, `64_64_5968_4098_val_x_onehot.npy`, `64_64_5968_4098_val_y_onehot.npy` | Tải theo link trong notebook, đặt **cùng thư mục** với notebook |
| 3_Emotion_Reg_CNN | `fer2013_training_onehot.csv`, `fer2013_publictest_onehot.csv` | Link Drive đã hỏng. Chạy `python prepare_fer2013_csv.py` ở thư mục `BTL03` |

Nhãn FER2013: 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral.

## Thông số chính

| | Optimizer | Batch | Epoch |
|---|---|---|---|
| 1_MNIST_CNN | SGD, lr = 0.01 | 128 | 30 |
| 2_Human_Gender_CNN | Adam, lr = 1e-4 | 128 | 30 |
| 3_Emotion_Reg_CNN | Adam, lr = 1e-4 | 128 | 15 |

## Ghi chú

- Đã chạy thử `1_MNIST_CNN` trên toàn bộ MNIST: val_acc ≈ 0.90 sau 2 epoch.
- `np.loadtxt` đọc file FER2013 train (~240 MB) mất vài giây và tốn khoảng 0,5 GB RAM.
- Ảnh FER2013 giữ giá trị pixel 0–255 như bản gốc, không chuẩn hoá thêm.
- Phiên bản có data augmentation và EarlyStopping của bài cảm xúc và giới tính nằm trong [../Training Utilities/](../Training%20Utilities/).
