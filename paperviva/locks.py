"""A file that only one program can hold at a time. The computer frees it when the program ends, also after a crash."""
import os
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep


def hold(file: Path):
    """The open file, which holds the lock until it is closed. None: another program has it."""
    file.parent.mkdir(parents=True, exist_ok=True)
    held = open(file, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            held.seek(0)
            msvcrt.locking(held.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        held.close()
        return None
    return held


@contextmanager
def held(file: Path, wait: float):
    """Waits for its turn. Raises TimeoutError when the other program takes too long."""
    end = monotonic() + wait
    while not (lock := hold(file)):
        if monotonic() > end:
            raise TimeoutError(file.name)
        sleep(.05)
    try:
        yield
    finally:
        lock.close()
