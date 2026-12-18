"""PS3.3 C.7.6.5 intervals are not interchangeable with a display-rate hint."""
from dataclasses import FrozenInstanceError
import pytest
from pydicom.dataset import Dataset
from pydicom.tag import Tag

from isotome_core.cine_timing import cine_timing
from isotome_core.dicom_scanner import _read_frames
from tests.test_ordinary_multiframe import clip

FIXED, VECTOR = Tag(0x00181063), Tag(0x00181065)


def header():
    ds = Dataset()
    ds.FrameTime = 40
    ds.FrameTimeVector = [0, 25, 60, 15]
    ds.FrameDelay = 23.5
    ds.RecommendedDisplayFrameRate = 17
    ds.CineRate = 30
    return ds


@pytest.mark.parametrize("pointer,source,times", [
    (FIXED, "FrameTime", (0., 40., 80., 120.)),
    (VECTOR, "FrameTimeVector", (0., 25., 85., 100.)),
])
def test_pointer_selects_only_one_clock(pointer, source, times):
    ds = header()
    ds.FrameIncrementPointer = pointer
    result = cine_timing(ds, 4)
    assert result.times_ms == times and result.source == source
    assert not result.reason and result.recommended_fps == 17
    assert result.frame_delay_ms == 23.5
    assert result.interval_after(0) == times[1]
    assert result.interval_after(2) == times[3] - times[2]
    assert result.interval_after(-1) is result.interval_after(3) is None
    with pytest.raises(FrozenInstanceError):
        result.times_ms = ()


@pytest.mark.parametrize("pointer", [None, Tag(0x00180040), [FIXED, VECTOR], [FIXED, Tag(0x00180040)]])
def test_no_unique_time_pointer_keeps_hint_only(pointer):
    ds = header()
    if pointer:
        ds.FrameIncrementPointer = pointer
    result = cine_timing(ds, 4)
    assert not result.times_ms and not result.source and result.reason
    assert result.interval_after(0) is None
    assert result.recommended_fps == 17


@pytest.mark.parametrize("vector", [[1, 2, 3, 4], [0, 5, -1, 20], [0, 0, 0, 0],
                                     [0, 20, 10], [0, 20, 10, 20, 10], [0, 1, float("inf"), 2],
                                     [0, 1, float("nan"), 2], [0, 1e308, 1e308, 2], [0, 1e25, 1, 1], None])
def test_invalid_vector_never_falls_back_to_unpointed_fixed_value(vector):
    ds = header()
    ds.FrameIncrementPointer = VECTOR
    ds.FrameTimeVector = vector
    timing = cine_timing(ds, 4)
    assert timing.reason and not timing.times_ms


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), 1e308, [10, 2], None])
def test_invalid_fixed_never_substitutes_cine_rate(value):
    ds = header()
    ds.FrameIncrementPointer, ds.FrameTime = FIXED, value
    ds.RecommendedDisplayFrameRate = 0
    result = cine_timing(ds, 4)
    assert not result.times_ms and result.reason and result.recommended_fps is None


@pytest.mark.parametrize("count", [0, 1, -10, True, 1000000000, 3.5])
def test_count_bound_precedes_time_allocation(count):
    ds = header()
    ds.FrameIncrementPointer = FIXED
    assert not cine_timing(ds, count).times_ms


def test_scanner_shares_one_clock_per_file(tmp_path):
    ds, _ = clip()
    ds.FrameIncrementPointer = VECTOR
    ds.FrameTimeVector = [0, 50, 80]
    path = tmp_path / "US.dcm"
    ds.save_as(path, enforce_file_format=True)
    frames = _read_frames(path)
    assert len(frames) == 3
    clock = frames[0].cine_timing
    assert clock.times_ms == (0., 50., 130.)
    assert all(item.cine_timing is clock for item in frames)
    assert "times_ms" not in repr(frames[0])
