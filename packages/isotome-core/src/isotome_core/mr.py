"""MR display policy and conservative single-volume eligibility.

MR intensities have no universal tissue scale. Echoes, diffusion encodings and
time points must not be silently treated as additional spatial slices.
"""
from collections.abc import Sequence
from math import isfinite
import numpy as np

from isotome_core.messages import message as _msg
from isotome_core.model.dicom_types import MrParameters, WindowLevel
from isotome_core.render_cancellation import check_render_cancelled

MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"
MR_MINIMUM_WINDOW = 0.001
from isotome_core.mr_frames import ENHANCED_MR_CLASSES


def _number(dataset, keyword):
    try:
        value = getattr(dataset, keyword, None)
        if not isinstance(value, (str, bytes)) and hasattr(value, "__len__"):
            value = value[0]
        number = float(value)
        return number if isfinite(number) else None
    except (TypeError, ValueError, IndexError):
        return None


def _strings(value):
    if isinstance(value, str):
        return (value.upper(),) if value else ()
    return tuple(str(item).upper() for item in (value or ()))


def _first_item(dataset, keyword):
    items = getattr(dataset, keyword, None)
    if items is None:
        return dataset
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise ValueError("Invalid MR sequence")
    if not items:
        return dataset
    if not hasattr(items[0], "get"):
        raise ValueError("Invalid MR sequence item")
    return items[0]


def read_mr_parameters(dataset):
    if str(getattr(dataset, "Modality", "")).upper() != "MR":
        return None
    diffusion = _first_item(dataset, "MRDiffusionSequence")
    direction = _first_item(diffusion, "DiffusionGradientDirectionSequence")
    orientation = getattr(direction, "DiffusionGradientOrientation", None)
    if orientation is not None and (isinstance(orientation, (str, bytes))
                                    or not isinstance(orientation, Sequence)
                                    or len(orientation) != 3):
        raise ValueError("Invalid MR gradient orientation")
    return MrParameters(
        repetition_time=_number(dataset, "RepetitionTime"),
        echo_time=_number(dataset, "EchoTime"),
        inversion_time=_number(dataset, "InversionTime"),
        flip_angle=_number(dataset, "FlipAngle"),
        field_strength=_number(dataset, "MagneticFieldStrength"),
        echo_number=_number(dataset, "EchoNumbers"),
        b_value=_number(diffusion, "DiffusionBValue"),
        diffusion_direction=_strings(orientation),
        temporal_position=_number(dataset, "TemporalPositionIdentifier"),
        image_type=_strings(getattr(dataset, "ImageType", ())),
        component=str(getattr(dataset, "ComplexImageComponent", "")).upper(),
        stack_id=str(getattr(dataset, "StackID", "")),
    )


def _finite_tails(pixels: np.ndarray) -> tuple[np.ndarray, int]:
    """Keep exact 1st/99th percentile ranks without copying a full volume.

    The final finite count cannot exceed pixels.size. A value outside both
    retained tails already has too many smaller and larger neighbours to
    affect the answer, even if every remaining chunk consists of padding.
    """
    block_size = 1 << 20
    if pixels.size <= block_size:
        finite = pixels[np.isfinite(pixels)]
        return finite, finite.size

    keep = pixels.size // 100 + 2
    tails = np.empty(0, dtype=pixels.dtype)
    count = 0
    # Scan in memory order, including transposed or flipped MPR grids.
    chunks = np.nditer(pixels, flags=["buffered", "external_loop"],
                       order="K", buffersize=max(block_size, keep))
    for block in chunks:
        check_render_cancelled()
        finite = block[np.isfinite(block)]
        if not finite.size:
            continue
        count += finite.size
        tails = np.concatenate((tails, finite))
        if tails.size > 2 * keep:
            tails.partition((keep - 1, -keep))
            tails = np.concatenate((tails[:keep], tails[-keep:]))
    return tails, count


def automatic_mr_window(pixels) -> WindowLevel:
    """Linear 1st/99th percentiles of all finite values, including real zeros."""
    pixels = np.asarray(pixels)
    if _use_volume_histograms(pixels):
        return mr_volume_windows(pixels)[0]
    return _percentile_window(*_finite_tails(pixels))


def _use_volume_histograms(pixels):
    # A 2D frame needs no projection window. Preserve the lightweight path
    # for small planes and sparse images encountered during scrolling.
    return pixels.ndim >= 3 and pixels.dtype == np.float32 and pixels.size > 1 << 20


def _window_ranks(count):
    i, remainder = divmod(count - 1, 100)
    j = i + int(remainder > 0)
    return (0, i, j, count - 1 - j, count - 1 - i, count - 1), remainder / 100


def _float32_window_samples(pixels):
    """Exact finite order statistics in two bounded passes, without sorting the volume.

    IEEE binary32 magnitudes sort lexicographically by their high and low
    16-bit words. Negative values reverse both orders. A high word with an
    all-ones exponent (0x7f80–0x7fff or 0xff80–0xffff) is never finite.
    """
    def blocks():
        return np.nditer(pixels.view(np.uint32), flags=["buffered", "external_loop"],
                         order="K", buffersize=1 << 20)

    counts = np.zeros(65536, dtype=np.int64)
    for block in blocks():
        check_render_cancelled()
        counts += np.bincount(block >> 16, minlength=65536)
    order = np.r_[0xff7f:0x7fff:-1, 0:0x7f80]
    cumulative = counts[order].cumsum()
    count = int(cumulative[-1])
    if not count:
        return None
    ranks, weight = _window_ranks(count)
    positions = cumulative.searchsorted(ranks, side="right")
    high_words = order[positions]
    offsets = ranks - cumulative[positions] + counts[high_words]

    # At most six low-word histograms, even for a billion-voxel acquisition.
    lower = {int(word): np.zeros(65536, dtype=np.int64) for word in high_words}
    for block in blocks():
        check_render_cancelled()
        high = block >> 16
        for word, histogram in lower.items():
            matches = block[high == word]
            if matches.size:
                histogram += np.bincount(matches & 0xffff, minlength=65536)
    samples = np.empty(6, dtype=np.uint32)
    for n, (word, offset) in enumerate(zip(high_words, offsets, strict=True)):
        if word & 0x8000:
            offset = counts[word] - 1 - offset
        low = lower[word].cumsum().searchsorted(offset, side="right")
        samples[n] = (int(word) << 16) | int(low)
    return samples.view(np.float32), weight


def _percentile_window(tails, count):
    if not count:
        return WindowLevel(0.5, 1.0)
    ranks, weight = _window_ranks(count)
    # The top two order statistics are relative to the retained upper tail.
    i, j = ranks[1:3]
    tails.partition((i, j, -i - 1, -j - 1))
    low, high = float(tails[i]), float(tails[-i - 1])
    low += weight * (float(tails[j]) - low)
    high += weight * (float(tails[-j - 1]) - high)
    if high <= low:
        low, high = float(tails.min()), float(tails.max())
    return WindowLevel((low + high) / 2, max(high - low, MR_MINIMUM_WINDOW))


def mr_volume_windows(pixels: np.ndarray) -> tuple[WindowLevel, WindowLevel]:
    """Robust automatic window and full-range MIP window on the same finite data."""
    pixels = np.asarray(pixels)
    if not _use_volume_histograms(pixels):
        tails, count = _finite_tails(pixels)
        automatic = _percentile_window(tails, count)
        if not count:
            return automatic, automatic
        low, high = float(tails.min()), float(tails.max())
        return automatic, WindowLevel((low + high) / 2, max(high - low, MR_MINIMUM_WINDOW))
    result = _float32_window_samples(pixels)
    if result is None:
        return (WindowLevel(0.5, 1.0),) * 2
    values, weight = result
    # Interpolate in double precision so extreme float32 samples cannot overflow.
    first, low, next_low, next_high, high, last = map(float, values)
    low += weight * (next_low - low)
    high += weight * (next_high - high)
    full = WindowLevel((first + last) / 2, max(last - first, MR_MINIMUM_WINDOW))
    if high <= low:
        return full, full
    return WindowLevel((low + high) / 2, max(high - low, MR_MINIMUM_WINDOW)), full


def mr_image_error(sop_class_uid, number_of_frames, photometric, samples=1, frame_index=None):
    if not ((sop_class_uid == MR_IMAGE_STORAGE and number_of_frames == 1)
            or (sop_class_uid in ENHANCED_MR_CLASSES and frame_index is not None
                and 0 <= frame_index < number_of_frames)):
        return _msg('mr.unsupportedFormat')
    if photometric not in ('MONOCHROME1', 'MONOCHROME2') or samples != 1:
        return _msg('mr.unsupportedPixels')
    return ''


def validate_mr_dataset(dataset):
    if str(getattr(dataset, 'Modality', '')).upper() != 'MR':
        return
    if 'MOSAIC' in _strings(getattr(dataset, 'ImageType', ())):
        raise ValueError(_msg('mr.mosaic'))
    error = mr_image_error(str(getattr(dataset, 'SOPClassUID', '')),
                           int(getattr(dataset, 'NumberOfFrames', 1)),
                           str(getattr(dataset, 'PhotometricInterpretation', '')),
                           int(getattr(dataset, 'SamplesPerPixel', 1)),
                           getattr(dataset, '_voxplane_frame_index', None))
    if error:
        raise ValueError(error)


def mr_series_error(series, *, volume=False):
    if series.modality.upper() != 'MR':
        return ''
    if not series.instances:
        return _msg('mr.unsupportedPixels')
    for item in series.instances:
        if volume and item.invalid_pet_mr_rescale:
            return _msg("pixel.invalidRescale")
        if item.mr_support_error:
            return item.mr_support_error
        if (item.rows or 0) <= 0 or (item.columns or 0) <= 0:
            return _msg('mr.unsupportedPixels')
        if item.mr_parameters and 'MOSAIC' in item.mr_parameters.image_type:
            return _msg('mr.mosaic')
        error = mr_image_error(item.sop_class_uid, item.number_of_frames,
                               item.photometric_interpretation, item.samples_per_pixel, item.frame_index)
        if error:
            return error
    if not volume:
        return ''
    if len(series.instances) < 2:
        return _msg('mr.geometry')
    first = series.instances[0]
    for item in series.instances:
        if (item.mr_parameters != first.mr_parameters
                or item.mr_dimension_indices != first.mr_dimension_indices):
            return _msg('mr.mixedDimensions')
        if item.mr_parameters and {'LOCALIZER', 'SCOUT'}.intersection(item.mr_parameters.image_type):
            return _msg('mr.localizer')
        if (item.rows != first.rows or item.columns != first.columns
                or item.pixel_spacing is None or item.pixel_spacing != first.pixel_spacing
                or item.image_orientation_patient != first.image_orientation_patient
                or item.frame_of_reference_uid != first.frame_of_reference_uid
                or item.photometric_interpretation != first.photometric_interpretation):
            return _msg('mr.geometry')
    try:
        from isotome_core.volume_view import validate_volume_series
        validate_volume_series(series)
    except ValueError:
        return _msg('mr.geometry')
    return ''


def mr_view_error(series, view):
    if series is None or series.modality.upper() != 'MR' or view == 'tag':
        return ''
    if view in ('4d', 'fusion', 'petctfusion'):
        return _msg('mr.unsupportedView')
    if view in ('2d', 'montage', 'compare2d', 'mpr', '3d'):
        return mr_series_error(series, volume=view in ('mpr', '3d'))
    return ''


def validate_mr_series(series, *, volume=False):
    error = mr_series_error(series, volume=volume)
    if error:
        raise ValueError(error)


def format_mr_parameters(parameters):
    if parameters is None:
        return ''
    values = [('TR', parameters.repetition_time, 'ms'),
              ('TE', parameters.echo_time, 'ms'),
              ('TI', parameters.inversion_time, 'ms'),
              ('FA', parameters.flip_angle, '°'),
              ('B0', parameters.field_strength, 'T'),
              ('b', parameters.b_value, 's/mm²')]
    entries = [f'{label}: {value:g} {unit}' for label, value, unit in values if value is not None]
    return '\n'.join(' · '.join(entries[index:index + 2]) for index in range(0, len(entries), 2))


def mr_group_key(item):
    return item.mr_parameters, item.mr_dimension_indices, bool(item.mr_support_error)


def mr_capture_uid(series):
    """Alternate ID only when a pre-grouping MR workspace owns the source UID."""
    from hashlib import sha256
    if (series.modality.upper() != "MR" or not series.instances
            or not all(item.image_facts for item in series.instances)):
        return None
    source = series.instances[0].series_instance_uid
    digest = sha256(("MR capture:" + source).encode()).digest()[:16]
    return "2.25." + str(int.from_bytes(digest, "big"))


def split_mr_series(instances, build):
    """Stable display groups; the source Series/SOP UIDs and files stay intact.

    Hash every MR group, including a single group, so incremental imports never
    rename an already displayed group when another echo or time point arrives.
    """
    from collections import defaultdict
    from dataclasses import replace
    from hashlib import sha256
    groups = defaultdict(list)
    if not instances or instances[0].modality.upper() != "MR":
        return [build(instances)]
    for item in instances:
        groups[mr_group_key(item)].append(item)
    records = []
    for key, members in groups.items():
        record = build(members)
        digest = sha256((record.series_instance_uid + repr(key)).encode()).digest()[:16]
        uid = "2.25." + str(int.from_bytes(digest, "big"))
        p = members[0].mr_parameters
        parts = []
        if p:
            if p.component: parts.append(p.component)
            if p.echo_time is not None: parts.append(f"TE={p.echo_time:g}")
            if p.b_value is not None: parts.append(f"b={p.b_value:g}")
            if p.temporal_position is not None: parts.append(f"t={p.temporal_position:g}")
            if p.diffusion_direction: parts.append("g=" + ",".join(f"{float(v):.3g}" for v in p.diffusion_direction))
            if p.stack_id: parts.append("stack=" + p.stack_id)
        if members[0].mr_dimension_indices:
            parts.append("dim=" + "/".join(str(value[-1]) for value in members[0].mr_dimension_indices))
        description = record.series_description
        if parts: description += " [" + " · ".join(parts) + "]"
        records.append(replace(record, series_instance_uid=uid, series_description=description))
    return records
