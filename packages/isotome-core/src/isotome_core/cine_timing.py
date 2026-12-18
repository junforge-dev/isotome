"""Ordinary cine timing facts from PS3.3 C.7.6.5 and C.7.6.6."""
from dataclasses import dataclass, field
from math import isfinite

from pydicom.dataset import Dataset

from isotome_core.ordinary_frames import MAX_INDEXED_FRAMES, sc_slice_locations


@dataclass(frozen=True, slots=True)
class CineTiming:
    # Elapsed from the first frame, not from content time. No duration is
    # specified for the last frame and no time is inferred for looping.
    times_ms: tuple[float, ...] = field(default=(), repr=False, hash=False)
    source: str = ""
    reason: str = ""
    recommended_fps: int | None = None
    frame_delay_ms: float | None = None

    def interval_after(self, index: int) -> float | None:
        if 0 <= index < len(self.times_ms) - 1:
            return self.times_ms[index + 1] - self.times_ms[index]
        return None


def _finite(value):
    try:
        number = float(value)
        return number if isfinite(number) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _slice_stack(ds, count):
    slices, vector = ds.get("NumberOfSlices"), ds.get("SliceVector")
    if slices is not None and slices != count:
        return False
    if vector is None:
        return slices == count
    try:
        return len(vector) == count and set(vector) == set(range(1, count + 1))
    except TypeError:
        return False


def cine_timing(ds: Dataset, count: int) -> CineTiming:
    """Only use an unambiguous pointer to a valid sequence of inter-frame times."""
    fps = _finite(ds.get("RecommendedDisplayFrameRate"))
    recommended = int(fps) if fps and fps > 0 and fps.is_integer() else None
    delay = _finite(ds.get("FrameDelay"))

    def unavailable(reason):
        return CineTiming(reason=reason, recommended_fps=recommended, frame_delay_ms=delay)

    if type(count) is not int or not 2 <= count <= MAX_INDEXED_FRAMES:
        return unavailable("frame_count")
    pointer = ds.get("FrameIncrementPointer")
    # A slice vector or the positions of converted SC planes describe
    # storage order, even if a vendor also supplied an unpointed FrameTime.
    if ((pointer == 0x00540080 and _slice_stack(ds, count))
            or (pointer == 0x00182005 and sc_slice_locations(ds, count))
            or (pointer == 0x52009230 and ds.get("PerFrameFunctionalGroupsSequence"))):
        return unavailable("spatial_frames")
    if not isinstance(pointer, int) or pointer not in (0x00181063, 0x00181065):
        return unavailable("frame_increment_pointer")
    times = [0.]
    if pointer == 0x00181063:
        source = "FrameTime"
        step = _finite(ds.get(source))
        if step is None or step <= 0 or not isfinite(step * (count - 1)):
            return unavailable("frame_time")
        times.extend(i * step for i in range(1, count))
    else:
        source = "FrameTimeVector"
        values = ds.get(source)
        if (not hasattr(values, "__len__") or isinstance(values, (bytes, str))
                or len(values) != count or _finite(values[0]) != 0):
            return unavailable("frame_time_vector")
        for i in range(1, count):
            delta = _finite(values[i])
            total = times[-1] + delta if delta is not None else None
            if total is None or not isfinite(total) or total <= times[-1]:
                return unavailable("frame_time_vector")
            times.append(total)
    return CineTiming(tuple(times), source, recommended_fps=recommended, frame_delay_ms=delay)
