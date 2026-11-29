# CNN + LSTM

| Notebook | Nội dung |
|---|---|
| [MNIST_CNN_LSTM.ipynb](MNIST_CNN_LSTM.ipynb) | Mỗi mẫu là một **chuỗi ảnh MNIST** (tối đa 8 ảnh). Model dự đoán **tổng các chữ số** trong chuỗi (bài toán hồi quy). |

## Kiến trúc

1. **CNN** chạy độc lập trên từng ảnh trong chuỗi, tương đương `TimeDistributed` của Keras: tensor `(B, T, 1, 28, 28)` được reshape thành `(B·T, 1, 28, 28)`, đưa qua CNN, rồi đổi về `(B, T, 2304)`.
2. **LSTM 1** trả về toàn bộ chuỗi, **LSTM 2** chỉ lấy bước thời gian cuối.
3. Dropout 0.22 → `Linear(128, 1)` cho ra giá trị tổng.

## Dữ liệu

MNIST tự tải về `./data/`. Notebook tự ghép ảnh thành chuỗi với seed 2018, giống hệt bản gốc.

## Thông số chính

| Loss | Optimizer | Batch | Epoch |
|---|---|---|---|
| MAE (`nn.L1Loss`) | SGD, lr = 0.01 | 128 | 30 |

## Ghi chú

- Tập chuỗi train chiếm khoảng **1,5 GB RAM**. Nên đóng notebook này (shutdown kernel) trước khi chạy các notebook nặng khác.
- `history` chỉ có `loss` và `val_loss`, vì đây là bài hồi quy và bản gốc không theo dõi accuracy.
- Số tham số của model PyTorch (1.748.097) nhiều hơn bản Keras 1.024, do LSTM của PyTorch dùng hai vector bias cho mỗi lớp.
- Lớp cuối vẫn mang tên `fc3_10ways_softmax` cho khớp bản gốc, dù thực tế không có softmax.
