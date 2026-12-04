import datetime as dt
import re
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path


def utf8_console() -> None:
    """Windows: khi chuyển hướng output (> log.txt, pipe, wandb) console dùng cp1252, in tiếng Việt sẽ crash.

    Gọi ở đầu main() của mọi lệnh `python -m gtsrb...`.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")  # mã màu / xóa dòng của wandb: giữ trên màn hình, bỏ khi ghi file


class _Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, data):
        self.stream.write(data)
        self.file.write(_ANSI.sub("", data))
        return len(data)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):  # isatty, encoding, fileno... lấy từ stream gốc
        return getattr(self.stream, name)


@contextmanager
def tee_output(path: Path):
    """Vừa in ra màn hình vừa ghi nối tiếp (UTF-8) mọi stdout/stderr vào `path`, kể cả traceback khi lỗi.

    Chạy lại với --resume thì ghi tiếp vào cùng file, có dòng tiêu đề mới.
    """
    # buffering=1: ghi xuống đĩa từng dòng, để tiến trình bị tắt ngang (đóng cửa sổ, mất điện) vẫn còn log
    f = open(path, "a", encoding="utf-8", errors="replace", buffering=1)
    f.write(f"\n===== {dt.datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(sys.argv)}\n")
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(old_out, f), _Tee(old_err, f)
    try:
        yield
    except BaseException:
        f.write(traceback.format_exc())
        raise
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        f.close()
