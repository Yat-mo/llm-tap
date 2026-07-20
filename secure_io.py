"""Small helpers for writing llm-tap's sensitive local data privately."""

import os
from typing import TextIO


def ensure_private_directory(path: str) -> str:
    """Create a directory and restrict it to the current user on POSIX."""
    os.makedirs(path, mode=0o700, exist_ok=True)
    if os.name != "nt":
        os.chmod(path, 0o700)
    return path


def ensure_private_file(path: str) -> str:
    """Restrict an existing file to the current user on POSIX."""
    if os.name != "nt" and os.path.exists(path):
        os.chmod(path, 0o600)
    return path


def open_private_text(path: str, *, encoding: str = "utf-8") -> TextIO:
    """Open a text file for replacement without inheriting a permissive umask."""
    parent = os.path.dirname(os.path.abspath(path))
    ensure_private_directory(parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        if os.name != "nt":
            os.fchmod(fd, 0o600)
        return os.fdopen(fd, "w", encoding=encoding)
    except BaseException:
        os.close(fd)
        raise
