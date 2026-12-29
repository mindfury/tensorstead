"""Locate the rank key provisioned by the node operator."""

import os
import stat
from pathlib import Path

HOST_SETTING = "TENSORSTEAD_TENSORFOLD_RANK_SECRET_FILE"
CONTAINER_SETTING = "TF_RANK_SECRET_FILE"
CONTAINER_PATH = "/run/tensorstead/tensorfold-rank.key"
ERROR_MESSAGE = (
    f"set {HOST_SETTING} to an absolute path to an owner-readable private rank key "
    "(32 to 4096 bytes) with the same contents on every participating node"
)


def configured_file() -> Path | None:
    location = Path(os.environ.get(HOST_SETTING, ""))
    if not location.is_absolute():
        return None
    try:
        info = location.lstat()
    except OSError:
        return None
    mode = info.st_mode
    if (
        stat.S_ISREG(mode)
        and mode & stat.S_IRUSR
        and not mode & (stat.S_IRWXG | stat.S_IRWXO)
        and 32 <= info.st_size <= 4096
    ):
        return location
    return None
