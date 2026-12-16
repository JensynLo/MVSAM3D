"""Small process-level helpers."""

import ctypes
import gc
import os
import time
import zipfile
from pathlib import Path

from loguru import logger


def release_host_memory():
    """Models are built on the CPU and moved to the GPU; glibc keeps the freed host memory. The
    remoteGPU container has a 32 GB cgroup limit shared with other jobs, so give it back."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


# The shared /data (seaweedfs / Alluxio FUSE) drops out now and then: EIO, ENOTCONN ("Transport
# endpoint is not connected"), truncated reads. Reads and writes there go through retry_io.
IO_ERRORS = (OSError, EOFError, zipfile.BadZipFile)


def retry_io(fn, *args, tries: int = 8, wait: float = 15.0, what: str = "", **kwargs):
    """fn(*args, **kwargs), retried after `wait` s on an I/O error, at most `tries` times."""
    for attempt in range(1, tries + 1):
        try:
            return fn(*args, **kwargs)
        except IO_ERRORS as e:
            if attempt == tries:
                raise
            logger.warning(f"{what or getattr(fn, '__name__', 'io')}: {e!r}; retry {attempt}/{tries - 1} in {wait:.0f}s")
            time.sleep(wait)


def write_atomic(path, data, mode: str = "w"):
    """Write to path.tmp and rename, so an interrupted write never leaves a partial file behind."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, mode) as f:
        f.write(data)
    os.replace(tmp, path)
