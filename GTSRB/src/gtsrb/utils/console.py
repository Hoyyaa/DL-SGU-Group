import sys


def utf8_console() -> None:
    """Windows: khi chuyển hướng output (> log.txt, pipe, wandb) console dùng cp1252, in tiếng Việt sẽ crash.

    Gọi ở đầu main() của mọi lệnh `python -m gtsrb...`.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
