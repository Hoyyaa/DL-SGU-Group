# Training Utilities

Các kỹ thuật hỗ trợ huấn luyện, minh hoạ lại trên hai bài toán của [../CNN+MLP/](../CNN+MLP/).

| Notebook | Bài toán | Kỹ thuật minh hoạ |
|---|---|---|
| [2_Human_Gender_CNN.ipynb](2_Human_Gender_CNN.ipynb) | Phân loại giới tính (WIKI, 64×64) | ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard |
| [3_Emotion_Reg_CNN.ipynb](3_Emotion_Reg_CNN.ipynb) | Nhận diện cảm xúc (FER2013, 48×48) | Data augmentation + EarlyStopping |

## Tương ứng Keras → PyTorch

| Keras | PyTorch trong notebook |
|---|---|
| `ModelCheckpoint` | Lớp `ModelCheckpoint` tự viết: `torch.save(state_dict)` mỗi khi `val_loss` giảm |
| `EarlyStopping` | Lớp `EarlyStopping` tự viết: dừng khi `val_loss` không giảm sau `patience` epoch |
| `ReduceLROnPlateau` | `torch.optim.lr_scheduler.ReduceLROnPlateau` |
| `TensorBoard` | `torch.utils.tensorboard.SummaryWriter` (ghi vào `./logs`) |
| `ImageDataGenerator` | `torchvision.transforms.v2`: xoay ±45°, dịch 20%, lật ngang |

## Dữ liệu

- **Giới tính:** 4 file `64_64_*_onehot.npy`, đặt cùng thư mục với notebook.
- **Cảm xúc:** `fer2013_training_onehot.csv` và `fer2013_publictest_onehot.csv`. Tạo bằng `python prepare_fer2013_csv.py` ở thư mục `BTL03`.

## Checkpoint

- File được lưu theo mẫu `{epoch}-{loss}-{acc}-{val_loss}-{val_acc}.pt`, ví dụ `000023-0.2992-0.8898-0.3245-0.8787.pt`.
- Ô nạp model tự chọn file `.pt` có **val_loss nhỏ nhất** trong thư mục. Vì vậy hãy xoá các file `.pt` cũ trước khi huấn luyện lại, nếu chỉ muốn so trong lần chạy mới.
- `epochs = 100000` là cố ý: EarlyStopping sẽ dừng việc huấn luyện.

## TensorBoard

```bash
pip install tensorboard
tensorboard --logdir=./logs
```

Nếu chưa cài `tensorboard`, notebook vẫn chạy được, chỉ bỏ qua phần ghi log.

## Hình minh hoạ

- `checkpoints.png`, `tfboard.png`: ảnh chụp từ lần chạy bản Keras gốc (checkpoint `.hdf5`).
- `checkpoint_pytorch.png`: ảnh chụp checkpoint `.pt` từ bản PyTorch.

## Ghi chú

- Ở `ReduceLROnPlateau`, notebook đặt `patience = reduce_lr_after_epochs - 1`. Lý do: PyTorch giảm lr sau `patience + 1` epoch không cải thiện, còn Keras giảm sau `patience` epoch.
- Augmentation có bước pad viền 24 px (`padding_mode='edge'`) trước khi xoay/dịch rồi cắt lại 48×48, để giống `fill_mode='nearest'` của Keras.
