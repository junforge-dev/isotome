"""Best-effort macOS read hints for large stacks of single-frame CT files.

On a 3,600-slice local CT, read stalls added about 350 µs per file.
Ignore startup transients and require most of a 32-frame sample to stall
before issuing hints. Advance two slices at most, opening one descriptor
at a time. No worker, decoded data or open handle outlives a hint.
"""
import os
from os import open as _open
import stat
import sys
import time

from isotome_core.model.ui_models import DicomInstanceMeta
from isotome_core.source_identity import FileRevision

_DARWIN = sys.platform == "darwin" and hasattr(time, "thread_time_ns")
_CT_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
_MIN_FRAMES = 256
_MIN_BYTES = 128 * 1024
_PROBE_START = 16
_PROBE_END = _PROBE_START + 32
_DISTANCE = 2
_SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)


def _local_device():
    return os.stat("/").st_dev


def _wait_clock():
    # A heuristic for time spent off CPU, not a measure of bytes read.
    return time.perf_counter_ns() - time.thread_time_ns()


def _eligible(item: DicomInstanceMeta, device: int) -> bool:
    old = item.source_revision
    return (item.frame_index is None and item.sop_class_uid == _CT_IMAGE_STORAGE
            and isinstance(old, FileRevision) and old.path == str(item.path)
            and old.device == device and _MIN_BYTES <= old.size <= 1024 * 1024)


def _matches(info: os.stat_result, old: FileRevision) -> bool:
    # Do not materialize offline (SF_DATALESS) files or follow a replacement.
    return (stat.S_ISREG(info.st_mode) and not (getattr(info, "st_flags", 0) & _SF_DATALESS)
            and info.st_dev == old.device and info.st_ino == old.inode
            and info.st_size == old.size and info.st_mtime_ns == old.mtime_ns
            and info.st_ctime_ns == old.change)


def _advise(fd, size):
    import fcntl
    from struct import pack

    # Darwin sys/fcntl.h: F_RDADVISE, struct radvisory { off_t ra_offset; int ra_count; }.
    fcntl.fcntl(fd, 44, pack("@qi4x", 0, size))


def volume_read_ahead(instances: tuple[DicomInstanceMeta, ...], modality: str):
    """Return a before-frame hook. False retires the hook for this build."""
    if not _DARWIN or modality != "CT" or len(instances) < _MIN_FRAMES:
        return None
    try:
        device = _local_device()
    except OSError:
        return None
    if not _eligible(instances[0], device):
        return None

    last = stalls = 0

    def before_frame(index):
        nonlocal last, stalls
        if index < _PROBE_START:
            return True
        try:
            if index <= _PROBE_END:
                now = _wait_clock()
                if index > _PROBE_START and now - last >= 180_000:
                    stalls += 1
                last = now
                if index < _PROBE_END:
                    return True
                # Avoid extra opens on warm reads and isolated scheduler pauses.
                if stalls < 24:
                    return False

            if index + _DISTANCE >= len(instances):
                return False
            item = instances[index + _DISTANCE]
            if not _eligible(item, device) or not _matches(os.lstat(item.path), item.source_revision):
                return False
            fd = _open(item.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                info = os.fstat(fd)
                if not _matches(info, item.source_revision):
                    return False
                _advise(fd, info.st_size)
            finally:
                os.close(fd)
        except (OSError, NotImplementedError, ImportError):
            # Never replace the normal read, identity checks or decoding errors.
            return False
        return True

    return before_frame
