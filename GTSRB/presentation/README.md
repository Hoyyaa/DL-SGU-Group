# Slide thuyết trình (LaTeX Beamer)

`main.tex` là slide thuyết trình đồ án, bố cục theo slide mẫu của thầy trong thư mục Drive **DL-Course**
(`slide_paper_present_sample.pdf`; hai mẫu khác cùng thư mục: `ICIT24_Polyp_...pdf`, `Slide_Fusion_emotion_ASK23.pptx`).
Khổ 4:3, mục lục 5 phần: Giới thiệu, Nghiên cứu liên quan, Phương pháp, Thực nghiệm và thảo luận, Kết luận
(như mẫu), có slide Demo và trang cảm ơn.

- Biên dịch bằng **pdfLaTeX** (không cần XeLaTeX), tiếng Việt qua `\usepackage[T5]{fontenc}` + `babel` (gói `vntex`).
- Bản đầy đủ (50 trang): bối cảnh, bài toán, thách thức, RQ, đóng góp; GTSRB và các nghiên cứu liên quan;
  tiền xử lý (pixel, ROI, tensor, chia tập theo track, augmentation, điều kiện đánh giá); CNN, SmallCNN, ResNet-18,
  Plain-18 kèm công thức; huấn luyện, độ đo, thiết kế thí nghiệm, kiểm thử và gỡ lỗi; kết quả test, kiểm định RQ,
  phân tích lỗi, Grad-CAM; kết luận. Phần Demo và Phân công còn `\todo{...}` cho nhóm điền.
- `main_v1.tex`: bản cũ, giữ lại để tham khảo.
- Hình lấy từ hai nơi:
  - `../docs/figures/`: do notebook 01, 03–05 tạo ra, không chép vào thư mục này;
  - `figures/`: hình riêng cho slide (pixel, kênh màu, đường học và độ bền của E1), tạo bằng
    `python presentation/make_figures.py --skip-model` (đứng trong `GTSRB/`, cần `data/raw/Train` và cache).
    Bỏ `--skip-model` để vẽ thêm feature map và ví dụ dự đoán, cần `runs/e1_s44/best.pt` từ Drive.
- Số liệu trên slide lấy từ `results/eda_summary.json`, `results/test_summary.csv`, `results/main_table.csv`,
  `results/training_summary.csv`, `results/e1_s*/log.csv`. Sửa số thì sửa theo các file này, không gõ tay số mới.
- Chữ đỏ `\todo{...}` là chỗ nhóm còn phải điền (ngày, nhận xét hình, ảnh demo, phân công).

Có hai cách làm: **Overleaf** (không cài gì, hợp khi cả nhóm cùng sửa) hoặc **cài TeX trên máy** (biên dịch nhanh,
hình luôn khớp với repo). Chọn một trong hai.

---

## Cách 1: Overleaf (không cài gì)

1. Overleaf > New Project > Blank Project, đặt tên `GTSRB-slides`.
2. Tải lên `presentation/main.tex`. Overleaf không có thư mục cha `..`, nên với hình thì:
   - tải toàn bộ ảnh trong `docs/figures/` lên **thư mục gốc** của project Overleaf (cùng chỗ với `main.tex`);
   - tải thêm `logo_sgu.png` (xem mục "Logo" bên dưới).
   `\graphicspath{{../docs/figures/}{./}}` có cả `./` nên không cần sửa dòng nào.
3. Menu > Compiler: **pdfLaTeX**. Main document: `main.tex`. Bấm Recompile.
4. Sửa xong trên Overleaf thì tải `main.tex` về, chép đè vào `presentation/main.tex` rồi commit (Overleaf không tự đồng bộ
   với repo này). Hình thay đổi thì chạy lại notebook rồi tải hình mới lên.

---

## Cách 2: Cài trên máy

Cần: một bản TeX Live (hoặc MiKTeX) có beamer, PGF/TikZ, vntex (tiếng Việt), psnfss (Helvetica, pifont), và `latexmk`.

### Ubuntu / WSL (máy đang dùng: Ubuntu 24.04 trên WSL2)

```bash
sudo apt update
sudo apt install -y texlive-latex-recommended texlive-latex-extra texlive-pictures \
  texlive-fonts-recommended texlive-lang-other latexmk
```

| Gói apt | Dùng cho |
| --- | --- |
| `texlive-latex-recommended` | `beamer`, `xcolor`, `amsmath`, `graphicx` |
| `texlive-latex-extra` | các gói phụ beamer hay cần |
| `texlive-pictures` | `pgf` / `tikz` (khung nền, sơ đồ, mục lục) |
| `texlive-fonts-recommended` | `helvet`, `pifont` (psnfss), font URW |
| `texlive-lang-other` | `vntex` (bảng mã T5, font tiếng Việt) và `babel-vietnamese` |
| `latexmk` | tự chạy pdflatex đủ số lần |

Khoảng 1–1,5 GB. Muốn đủ mọi thứ, khỏi lo thiếu gói: `sudo apt install texlive-full` (~6 GB, lâu).

Kiểm tra:

```bash
pdflatex --version && latexmk --version
kpsewhich beamer.cls t5enc.def vietnamese.ldf helvet.sty pifont.sty tikz.sty
```

Lệnh `kpsewhich` phải in đủ 6 đường dẫn; dòng nào thiếu là chưa cài gói tương ứng trong bảng trên.

### Windows (không dùng WSL)

1. Cài **MiKTeX** (<https://miktex.org/download>), chọn "Install missing packages on-the-fly: Yes".
   Hoặc **TeX Live** (<https://tug.org/texlive/windows.html>, bản đầy đủ, lâu hơn nhưng không phải tải gói lúc chạy).
2. MiKTeX không kèm `latexmk` chạy được ngay vì cần Perl: cài **Strawberry Perl** (<https://strawberryperl.com>),
   hoặc bỏ latexmk và chạy `pdflatex main.tex` hai lần.
3. Lần biên dịch đầu MiKTeX sẽ hỏi tải `vntex`, `babel-vietnamese`, `pgf`, `beamer`...: đồng ý hết.

### macOS

Cài **MacTeX** (<https://tug.org/mactex/>) là đủ mọi gói, có sẵn `latexmk`.
Bản nhẹ BasicTeX thì thêm: `sudo tlmgr install beamer pgf vntex babel-vietnamese psnfss latexmk`.

---

## Biên dịch

Đứng trong thư mục `presentation/` (đường dẫn hình `../docs/figures/` tính từ đây):

```bash
cd presentation
latexmk -pdf main.tex
```

Ra `presentation/main.pdf`. Khi đang sửa, cho tự biên dịch lại mỗi lần lưu:

```bash
latexmk -pdf -pvc main.tex
```

Dọn file tạm (`.aux`, `.log`, `.nav`, `.snm`, `.toc`, `.out`, `.fls`, `.fdb_latexmk`):

```bash
latexmk -c
```

Không có latexmk: `pdflatex main.tex` chạy **hai lần** (lần hai mới có số trang và mục lục đúng).

### VS Code (đang dùng VS Code trên WSL)

1. Cài extension **LaTeX Workshop** (James Yu). Mở VS Code bằng `code .` trong WSL để extension chạy phía Linux,
   dùng TeX Live vừa cài bằng apt.
2. Mở `presentation/main.tex`, `Ctrl+S` là tự biên dịch (recipe mặc định "latexmk"), `Ctrl+Alt+V` xem PDF bên cạnh.
3. Ctrl+click vào PDF để nhảy tới dòng tương ứng trong `.tex` (SyncTeX).

LaTeX Workshop biên dịch trong thư mục của file `.tex` nên `../docs/figures/` vẫn đúng, không cần cấu hình thêm.

---

## Logo

`main.tex` dùng `logo_sgu.png` (góc trái trên mỗi slide), **chưa có trong repo**. Lấy logo Trường Đại học Sài Gòn
(PNG nền trong suốt), lưu thành `presentation/logo_sgu.png` (Overleaf: tải lên thư mục gốc). Chưa có file thì
slide vẫn biên dịch được, chỉ không hiện logo (`\IfFileExists` trong lệnh `\sgubg`).

## Commit gì

- Commit: `main.tex`, `README.md`, `logo_sgu.png`, `.gitignore`.
- Không commit file tạm của LaTeX (đã có `presentation/.gitignore`). `main.pdf` chỉ commit bản nộp cuối nếu nhóm thống nhất;
  bản nháp gửi nhau qua Drive.
- Làm trên nhánh `feat/slides`, không `git add .`: `git add presentation/main.tex presentation/README.md ...`.

## Lỗi thường gặp

| Thông báo | Nguyên nhân / cách sửa |
| --- | --- |
| `File 't5enc.def' not found` hoặc `Font T5/...` | thiếu `vntex`: `sudo apt install texlive-lang-other` |
| `Unknown option 'vietnamese'` (babel) | thiếu `babel-vietnamese`: cùng gói `texlive-lang-other` |
| `File 'tikz.sty' not found` | `sudo apt install texlive-pictures` |
| `File 'pifont.sty' / 'helvet.sty' not found` | `sudo apt install texlive-fonts-recommended` |
| `File 'xxx.png' not found` | chưa chạy notebook tạo hình (`docs/figures/`), hoặc biên dịch không đứng trong `presentation/` |
| Dấu tiếng Việt thành ô vuông / mất dấu | file không lưu UTF-8; trong VS Code chọn "Save with Encoding > UTF-8" |
| Số trang, mục lục sai | chạy thêm một lần (latexmk tự làm) |
| `Illegal unit of measure (pt inserted)` | có `\\` ngay trước dòng mở đầu bằng `[`, ví dụ `...\\` rồi `[2] K. He...`: LaTeX đọc `[2]` là khoảng cách. Dùng `\par` thay `\\` |
| `Overfull \vbox` | nội dung slide cao quá, đè lên dải màu chân trang: bớt chữ, thu nhỏ hình hoặc tách slide |
