# Others – Segmentation và Object Detection

| Notebook | Nội dung |
|---|---|
| [1_segnet.ipynb](1_segnet.ipynb) | **SegNet** (encoder–decoder) phân vùng ảnh độ sâu bàn tay 96×96 thành 7 lớp theo từng pixel. |
| [2_obj_detection.ipynb](2_obj_detection.ipynb) | **Phát hiện ô tô**: huấn luyện mạng fully-convolutional phân loại ô tô / không phải ô tô trên ảnh 64×64. Sau đó chạy mạng trên cả ảnh `test.jpg` để tạo heatmap, rồi vẽ khung quanh vùng có ô tô. |

## Dữ liệu

Cấu trúc thư mục notebook đang đọc:

```text
Others/
├── data/segnet/
│   ├── train/depth/   train/labels/
│   └── test/depth/    test/labels/
├── data_car/obj_detection/
│   ├── vehicles/<GTI_Far, GTI_Left, GTI_MiddleClose, GTI_Right, KITTI_extracted>/*.png
│   └── non-vehicles/<Extras, GTI>/*.png
└── test.jpg           # ảnh đường cao tốc 1280×720 dùng để thử phát hiện ô tô
```

Link tải gốc nằm trong từng notebook.

## Thông số chính

| | Loss | Optimizer | Batch | Epoch |
|---|---|---|---|---|
| 1_segnet | `CrossEntropyLoss` theo pixel | Adam, lr = 1e-4 | 8 | 15 |
| 2_obj_detection | `MSELoss` (nhãn +1 / −1, đầu ra tanh) | Adam, lr = 1e-3 | 128 | 5 |

## Ghi chú

- Cần cài `pip install scikit-image` (dùng `imread`, `resize`).
- `2_obj_detection` lưu trọng số vào `localize.pt`, sau đó nạp lại vào mạng `heatmodel` để chạy trên ảnh kích thước bất kỳ. Ô ngưỡng `> 0.99` quyết định vùng nào được coi là ô tô.
- Để tiết kiệm RAM, ảnh ô tô được giữ dạng `uint8` và chỉ đổi sang float theo từng batch. Model tự chuẩn hoá bằng `x/127.5 - 1`.
- Trong `1_segnet`, bản Keras gốc reshape đầu ra sai (lẫn lộn pixel và lớp). Bản PyTorch dùng softmax theo từng pixel như đúng ý đồ, nên kết quả có thể khác các output cũ.
