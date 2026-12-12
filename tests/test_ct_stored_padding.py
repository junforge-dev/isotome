import numpy as np
import pytest

from isotome_ai.ct_pixels import prepare_inference_hu, unpack_padding_region
from isotome_ai.ct_radiomics import prepare_radiomics_crop
from isotome_core.errors import IsotomeValueError


def test_stored_padding_overrides_aliased_hu_on_cropped_planes():
    hu = np.full((2, 3, 13), -1000, dtype=np.float32)
    stored = np.zeros(hu.shape[1:], dtype=bool)
    stored[1, [2, 9]] = True
    planes = {0: np.packbits(stored, axis=1).tobytes()}
    ranges = ((-1000, -1000), None)

    region = (slice(1, 3), slice(7, 12))
    np.testing.assert_array_equal(unpack_padding_region(planes[0], stored.shape, *region), stored[region])
    inferred = prepare_inference_hu(hu, ranges, stored_padding_planes=planes)
    np.testing.assert_array_equal(inferred[0], np.where(stored, -1024, hu[0]))
    np.testing.assert_array_equal(inferred[1], hu[1])
    assert np.all(hu == -1000)

    roi = np.ones((2, 2, 5), bool)
    options = dict(padding_hu_ranges=ranges, stored_padding_planes=planes)
    with pytest.raises(IsotomeValueError) as error:
        prepare_radiomics_crop(hu, roi, (0, 1, 7), np.eye(4), **options)
    assert error.value.code == "radiomics-invalid-hu"
    roi[0, 0, 2] = False
    image, mask, _, _, count = prepare_radiomics_crop(hu, roi, (0, 1, 7), np.eye(4), **options)
    assert count == 19 and np.all(image[mask != 0] == -1000)
