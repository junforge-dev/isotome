from pathlib import Path

import pytest
from pydicom.dataset import Dataset
from pydicom.uid import CTImageStorage, EnhancedCTImageStorage

from isotome_core.gsps import parse_gsps_dataset


@pytest.mark.parametrize(
    "related, effective, applicable",
    [
        ([(1,), (2,), (2,)], None, (1, 2)),
        ([(1,), (2,), (3,)], [(1,), (3,), (3,)], (1, 3)),
        ([(1, 2), (2,)], None, (2,)),
        ([(1,), (2,)], [(1, 2)], ()),
        ([(1, 2), (2,)], [(1,)], ()),
        ([(1,), (2,)], [(1,), (3,)], (1,)),
        ([(1, 2)], [(2,)], ()),
        ([], [(1,), (2,)], (1, 2)),
    ],
    ids=[
        "all", "subset", "frames-in-state", "frames-in-graphic", "inherited-frame-scope",
        "outside-state-scope", "outside-frame-restricted-state", "legacy-graphic-scope",
    ],
)
def test_parse_gsps_uses_all_distinct_instance_references(related, effective, applicable):
    enhanced = {args[0] for args in (*related, *(effective or ())) if len(args) > 1}

    def reference(number, frame=None):
        item = Dataset()
        item.ReferencedSOPInstanceUID = f"1.2.826.0.1.{number}"
        item.ReferencedSOPClassUID = EnhancedCTImageStorage if number in enhanced else CTImageStorage
        if frame is not None:
            item.ReferencedFrameNumber = frame
        return item

    graphic = Dataset()
    graphic.GraphicAnnotationUnits = "PIXEL"
    graphic.GraphicType = "POLYLINE"
    graphic.GraphicData = [0.5, 1.5, 2.5, 3.5]
    annotation = Dataset()
    annotation.GraphicLayer = "MEASURE"
    annotation.GraphicObjectSequence = [graphic]
    if effective is not None:
        annotation.ReferencedImageSequence = [reference(*args) for args in effective]
    state = Dataset()
    if related:
        series = Dataset()
        series.ReferencedImageSequence = [reference(*args) for args in related]
        state.ReferencedSeriesSequence = [series]
    state.GraphicAnnotationSequence = [annotation]

    parsed = parse_gsps_dataset(state, Path("presentation.dcm"))

    assert [item.referenced_sop_instance_uid for item in parsed] == [
        f"1.2.826.0.1.{number}" for number in applicable
    ]
    for item in parsed:
        measurement, = item.measurements
        assert [(point.x, point.y) for point in measurement.points] == [(0, 1), (2, 3)]
