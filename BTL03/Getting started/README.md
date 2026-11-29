# Getting started

Hai notebook khởi động: kiểm tra môi trường và một bài phân loại cổ điển trước khi vào mạng nơ-ron.

| Notebook | Nội dung |
|---|---|
| [getting_started.ipynb](getting_started.ipynb) | In phiên bản `torch`/`torchvision`, kiểm tra `torch.cuda.is_available()`, số GPU và tên từng GPU, rồi khai báo `device`. |
| [Iris_Bayesian_decision_making.ipynb](Iris_Bayesian_decision_making.ipynb) | Ra quyết định Bayes trên tập Iris: chuẩn bị dữ liệu, ước lượng tham số phân phối Gauss của từng lớp, phân loại theo xác suất hậu nghiệm và so sánh với `GaussianNB` của scikit-learn. |

## Dữ liệu

Không cần chuẩn bị gì: Iris có sẵn trong `sklearn.datasets.load_iris()`.

## Ghi chú

- Nên chạy `getting_started.ipynb` đầu tiên. Nếu kết quả là `False` dù máy có GPU NVIDIA, hãy cài lại PyTorch bản CUDA theo hướng dẫn tại pytorch.org.
- `Iris_Bayesian_decision_making.ipynb` chỉ dùng numpy/scikit-learn, không dùng Keras nên không phải chuyển đổi.
