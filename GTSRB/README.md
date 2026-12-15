# Phân loại biển báo giao thông GTSRB (môn Học sâu)

So sánh CNN nhỏ với ResNet-18 trên GTSRB (43 lớp), kiểm tra vai trò skip connection,
và xem augmentation độ sáng / làm mờ có giúp mô hình bền hơn với ảnh tối và ảnh mờ không.

- Chỉ số chính: **Macro-F1** (trung bình 3 seed: 42, 43, 44).
- Kế hoạch đầy đủ: mục 1–9 trong tài liệu kế hoạch của nhóm. Hợp đồng code: [docs/CONTRACTS.md](docs/CONTRACTS.md).
- Việc cần làm và ai làm: [docs/TASKS.md](docs/TASKS.md). Quy tắc cho AI trợ lý: [AGENTS.md](AGENTS.md).
- Câu hỏi nghiên cứu và tiêu chí kết luận: [docs/RQ.md](docs/RQ.md).

## Dữ liệu và mô hình đã huấn luyện (Google Drive)

**Link:** <https://drive.google.com/drive/folders/15tskf0KqV3uOdiol8SVzw58aOmmRQ3S_?usp=drive_link>

Dữ liệu đã xử lý và checkpoint quá nặng để đưa vào Git nên để trên Drive. Tải về rồi đặt đúng chỗ trong thư mục `GTSRB/`:

| Trên Drive | Đặt vào | Nội dung |
| --- | --- | --- |
| `data/gtsrb64.npz` | `data/processed/gtsrb64.npz` | cache train + val (39.209 ảnh 64×64, cắt theo ROI) |
| `data/gtsrb64_test.npz` | `data/processed/gtsrb64_test.npz` | cache test (12.630 ảnh), chỉ dùng trong `gtsrb.evaluate` |
| `runs/<exp>_s<seed>/` | `runs/<exp>_s<seed>/` | `best.pt` (chọn theo Macro-F1 val), `config.yaml`, `env.json` của 18 run E1–E6 × seed 42, 43, 44 |

`train.py` và `evaluate.py` tự kiểm tra cache khớp `data/splits/split_manifest.csv` (cùng thứ tự ảnh), nên tải nhầm
bản cũ sẽ báo lỗi chứ không chạy sai. Muốn tự tạo cache từ dữ liệu gốc thì xem mục "Chuẩn bị dữ liệu".
Log đầy đủ của từng run (`log.csv`, `train.log`, `env.json`, link W&B) nằm trong Git ở `results/<exp>_s<seed>/`.

### Các thí nghiệm

| Mã | Mô hình | Khác E2 ở đâu | RQ | val Macro-F1 (mean ± std, 3 seed) |
| --- | --- | --- | --- | --- |
| E1 | SmallCNN (99 nghìn tham số) | mô hình | RQ1 | 0,9353 ± 0,0095 |
| E2 | ResNet-18 (11,19 triệu) | (mốc so sánh) | RQ1, 2, 3 | 0,9842 ± 0,0024 |
| E3 | ResNet-18 | bỏ aug độ sáng | RQ3 | 0,9835 ± 0,0052 |
| E4 | ResNet-18 | bỏ aug làm mờ | RQ3 | 0,9877 ± 0,0042 |
| E5 | ResNet-18 | chỉ aug hình học | RQ3 | 0,9899 ± 0,0016 |
| E6 | Plain-18 (11,02 triệu) | bỏ skip connection | RQ2 | 0,9849 ± 0,0007 |

Số trên là tập **val** (dùng để chọn checkpoint), không phải kết quả cuối. Kết quả test và kết luận RQ:
`results/eval/`, `results/efficiency.csv`, `results/rq_compare.csv` (sau khi chấm, xem mục "Chấm điểm").
E1–E3 huấn luyện trên GTX 1650, E4–E6 trên Tesla T4 (Colab); xem phần hạn chế trong [docs/RQ.md](docs/RQ.md).

### Tái lập nhanh (không cần huấn luyện lại)

```bash
# sau khi cài đặt và tải data/ + runs/ từ Drive như bảng trên
python -m gtsrb.evaluate --run runs/e2_s42 runs/e2_s43 runs/e2_s44   # chấm test: ảnh gốc, tối, mờ
python -m gtsrb.compare                                               # kết luận RQ (cần đủ 18 run đã chấm)
```

Dự đoán một ảnh bất kỳ (biển báo đã cắt sát; `--roi x1 y1 x2 y2` để cắt theo khung trước):

```bash
python -m gtsrb.predict --run runs/e2_s43 anh.jpg          # in 5 lớp có xác suất cao nhất
```

Trong code: `from gtsrb.predict import load_model, preprocess, predict_topk, predict_image`
(`predict_image` thêm làm tối / làm mờ bằng đúng hàm chấm RQ3; app demo dùng hàm này).

### App demo (Streamlit)

Tải ảnh biển báo lên, xem top-k của ResNet-18 (E2), SmallCNN (E1), Plain-18 (E6) cạnh nhau, kéo thanh trượt
làm tối / làm mờ để thấy mô hình nào bền hơn. Mỗi thí nghiệm dùng seed có val Macro-F1 cao nhất:
`e2_s43`, `e1_s44`, `e6_s44`.

```bash
pip install streamlit huggingface_hub
streamlit run app/streamlit_app.py          # dùng runs/<run>/best.pt trên máy
```

Deploy lên Streamlit Community Cloud (máy chủ không có `runs/`, nên checkpoint đặt trên Hugging Face Hub):

1. Tạo model repo trên Hugging Face (ví dụ `<user>/gtsrb-checkpoints`), tải lên 3 file, giữ đúng đường dẫn:
   ```bash
   hf auth login
   hf upload <user>/gtsrb-checkpoints runs/e2_s43/best.pt e2_s43/best.pt
   hf upload <user>/gtsrb-checkpoints runs/e1_s44/best.pt e1_s44/best.pt
   hf upload <user>/gtsrb-checkpoints runs/e6_s44/best.pt e6_s44/best.pt
   ```
2. share.streamlit.io → Create app → repo này, nhánh `main`, file `GTSRB/app/streamlit_app.py`.
   Advanced settings: Python 3.11; Secrets: `GTSRB_HF_REPO = "<user>/gtsrb-checkpoints"`.
   Thư viện cài từ `app/requirements.txt` (torch bản CPU).
3. Repo Hugging Face để public thì không cần token. Nếu để private, thêm `HF_TOKEN = "..."` vào Secrets,
   tuyệt đối không ghi token vào code.

Huấn luyện lại một run: `python -m gtsrb.train --config configs/e2_resnet18.yaml --seed 42 --out_dir runs_new`
(seed lấy từ `--seed`; mỗi run ghi `config.yaml`, `env.json` để biết commit, GPU, phiên bản thư viện).

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest -q
```

## Chuẩn bị dữ liệu (làm 1 lần, đứng trong thư mục GTSRB/)

Đặt dữ liệu GTSRB (bản có `Train/`, `Test/`, `Meta/`, `Train.csv`, `Test.csv`) vào `data/raw/`.

```bash
python -m gtsrb.data.make_split --raw data/raw/Train      # -> data/splits/split_manifest.csv
python -m gtsrb.data.cache --raw data/raw/Train           # -> data/processed/gtsrb64.npz + data/splits/norm_stats.json
python -m gtsrb.data.cache --test_dir data/raw/Test --test_csv data/raw/Test.csv   # cache test (chỉ dùng lúc chấm cuối)
```

`split_manifest.csv` và `norm_stats.json` nằm trong Git. `data/raw/` và `data/processed/` thì không (quá nặng).
Chia train/val theo (lớp, track) với `split_seed=0`, nên mọi máy ra cùng một kết quả: 31.379 train / 7.830 val.

## Cấu trúc

```
GTSRB/
├── configs/            base.yaml + một file YAML cho mỗi thí nghiệm (chỉ ghi phần khác base)
├── data/               raw/ processed/ (không vào Git); splits/ (vào Git)
├── docs/               CONTRACTS.md, TASKS.md
├── src/gtsrb/
│   ├── data/           make_split.py, cache.py, dataset.py, corruptions.py 
│   ├── models/         __init__.py (Classifier, build_model, NETS), small_cnn.py ; resnet18.py, plain18.py 
│   ├── utils/          config.py (load_config, ROOT), seed.py (set_seed)
│   ├── train.py        huấn luyện 
│   ├── predict.py      dự đoán ảnh bất kỳ (CLI + hàm cho app)
│   └── evaluate.py     chấm test theo điều kiện orig / dark / blur 
├── app/                streamlit_app.py + requirements.txt (demo)
├── tests/              pytest; test_contracts.py là "đặc tả chạy được"
└── notebooks/          00 tái lập, 01 EDA, 03 mô hình và đường cong học (RQ2), 04 kết quả test và RQ,
                        05 phân tích lỗi và Grad-CAM; hình lưu ở docs/figures/, bảng ở results/
```

Notebook 03–05 chỉ đọc `results/` (log, kết quả test đã chấm) qua `gtsrb.analysis`; notebook 05 cần thêm
`results/eval/preds/e2_s43.npz`, cache test và `runs/e2_s43/best.pt` từ Drive. Mô hình dùng để phân tích lỗi và demo là
**E2 seed 43**, chọn theo val Macro-F1 cao nhất của E2, không theo test.

## Chạy huấn luyện

```bash
# thử pipeline: ~10% dữ liệu, tối đa 2 epoch, ghi vào thư mục tạm
python -m gtsrb.train --config configs/e1_small_cnn.yaml --seed 42 --out_dir runs_smoke --fast

# chạy thật (Colab: out_dir nằm trên Drive để không mất khi ngắt phiên)
python -m gtsrb.train --config configs/e1_small_cnn.yaml --seed 42 --out_dir /content/drive/MyDrive/gtsrb/runs

# Colab ngắt giữa chừng: chạy lại đúng lệnh trên, thêm --resume
```

Mỗi run ra `<out_dir>/<name>_s<seed>/` gồm `best.pt`, `last.pt`, `config.yaml`, `log.csv`, `env.json`,
`train.log` (bản chữ mọi thứ in ra màn hình, kể cả traceback khi lỗi; `--resume` ghi nối tiếp).
`log.csv` có thêm `train_acc`, `train_macro_f1` ở cuối: tính trên các batch vừa học (đã augmentation), chỉ để xem
khoảng cách train–val (overfit), không so trực tiếp với val. Run cũ (E1) không có hai cột này.
Thư mục đã có kết quả sẽ không bị ghi đè (cần `--resume`, hoặc xóa thư mục nếu muốn chạy lại từ đầu).
Sáu cấu hình thí nghiệm E1 đến E6 nằm trong `configs/`.

```bash
# tổng hợp mọi run trên VAL: epoch tốt nhất, Macro-F1, khoảng cách train–val, thời gian; mean ± std theo seed
python -m gtsrb.summarize --runs runs --out results   # -> results/runs_summary.csv, results/exp_summary.csv
```

## Chấm điểm trên tập test (chỉ sau tag `exp-v1`)

```bash
python -m gtsrb.data.cache --test_dir data/raw/Test --test_csv data/raw/Test.csv   # một lần
python -m gtsrb.evaluate --run runs/e2_s42 runs/e2_s43 runs/e2_s44 --conditions orig,dark,blur
```

Nạp `best.pt` (đã chọn theo val), chấm ở ảnh gốc, tối 0,70 / 0,55 / 0,35 và mờ σ 1,0 / 1,5 / 2,5
(`gtsrb.data.corruptions`). Ghi `results/eval/<name>_s<seed>.csv` và một dòng vào `results/efficiency.csv`
(params, latency ms/ảnh với batch 1). Run `--fast` bị từ chối; run `git_dirty` được cảnh báo.
`results/efficiency.csv` hiện tại đo trên **NVIDIA GeForce GTX 1650** (cả 18 run, cùng một máy); file không có cột
thiết bị, nên chấm lại trên máy khác thì ghi rõ tên máy ở đây và trong báo cáo.
Không dùng điểm test để chọn lr, epoch hay mô hình.

Dự đoán từng ảnh được lưu ở `results/eval/preds/<name>_s<seed>.npz` (không vào Git, chép lên Drive).
Khi đã chấm đủ 3 seed của các thí nghiệm, kết luận RQ theo tiêu chí đã chốt trong [docs/RQ.md](docs/RQ.md):

```bash
python -m gtsrb.compare      # -> results/rq_compare.csv: delta, delta từng seed, CI 95% bootstrap, kết luận
```

## Theo dõi bằng Weights & Biases, tuning, file Excel quản lý

```bash
wandb login                                   # một lần trên mỗi máy / mỗi phiên Colab
python -m gtsrb.train --config configs/e2_resnet18.yaml --seed 42 --out_dir runs --wandb
# không có mạng: WANDB_MODE=offline, chạy xong thì: wandb sync runs/e2_s42/wandb/offline-run-*

# B2: lưới lr x weight_decay trên val (không dùng test)
python -m gtsrb.tune --config configs/e2_resnet18.yaml --seed 42 --epochs 10 --out_dir runs_tune --wandb

# cập nhật file Excel (phân công, nhật ký huấn luyện, sự cố, thông số mô hình) từ các thư mục run
python -m gtsrb.report --runs runs --out docs/quan_ly_do_an.xlsx
```

Với `--wandb`, mỗi epoch ghi `train/loss`, `train/acc`, `train/macro_f1`, `val/loss`, `val/acc`, `val/macro_f1`,
`gap/macro_f1` (train − val), `lr`; cứ `wandb.log_every` bước
ghi chuẩn gradient toàn mạng (`grad/global_norm`), chuẩn gradient / trọng số và tỉ lệ grad/weight của từng khối
(`grad_norm/*`, `weight_norm/*`, `grad_to_weight/*`); `wandb.watch` ghi histogram gradient và trọng số.
So `grad_norm/*` theo độ sâu giữa E2 (ResNet-18) và E6 (Plain-18) để trả lời RQ2; lúc khởi tạo thì đo bằng
`python -m gtsrb.models.gradflow --seed 42 --wandb` (ghi `results/gradflow_s42.csv`).
Histogram của `wandb.watch` lấy gradient lúc backward nên khi bật AMP còn nhân hệ số `step/amp_scale`;
các chỉ số `grad_norm/*` thì đã chia lại về gradient thật.

## Quản lý thí nghiệm

- **Kết quả:** thư mục Google Drive chung ([link](https://drive.google.com/drive/folders/15tskf0KqV3uOdiol8SVzw58aOmmRQ3S_?usp=drive_link)). Checkpoint `.pt` chỉ để trên Drive, không vào Git; trong Git chỉ có log ở `results/<exp>_s<seed>/`.
- **Nhật ký:** [Google Sheet nhật ký của nhóm](https://docs.google.com/spreadsheets/d/1t4_F6lvIhWVvaiIDHhrGUbm_7eoYaDa0uASDpo6F24M/edit?gid=1909478080#gid=1909478080):
  phân công, nhật ký huấn luyện (mỗi run một dòng, cột ở mục 6 của `docs/CONTRACTS.md`), tổng hợp theo thí nghiệm,
  sự cố và cách xử lý. Người chạy tự ghi dòng của mình ngay sau khi run xong.
- Cột Macro-F1 test chỉ được điền sau khi đã gắn tag `exp-v1`.



## Quy ước làm việc

- Nhánh: `feat/<việc>`, `fix/<việc>`. Không push thẳng vào `main`. Mỗi PR cần một người khác xem.
- Mỗi PR có test chạy xanh (`pytest -q`) trước khi xin review.
- Không commit dữ liệu, `.npz`, `.pt`, `runs/`.
- Không sửa hợp đồng trong CONTRACTS.md một mình: sửa thì mở Issue và báo cả nhóm.
