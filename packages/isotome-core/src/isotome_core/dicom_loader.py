from __future__ import annotations

from isotome_core.messages import message as _msg
import os
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from isotome_core.ct import classic_ct_value_meta, ct_rescale, ct_uses_stored_values, validate_ct_dataset
from isotome_core.enhanced_frames import is_enhanced_ct
from isotome_core.model.dicom_types import VoiLut
from isotome_core.pixel_calibration import apply_modality_transform, fallback_unit, invalid_scalar_rescale, linear_rescale
from isotome_core.mr import MR_MINIMUM_WINDOW, automatic_mr_window, read_mr_parameters, validate_mr_dataset
from isotome_core.pet_quantification import pet_dose, pet_mapping_representable, radiopharmaceutical_item, safe_float
from isotome_core.render_cancellation import check_render_cancelled

from isotome_core.model import (
    DicomLoadResult,
    InstanceDisplayMeta,
    PixelUnitOption,
    PixelValueMeta,
    WindowLevel, RenderRequest,
)

if TYPE_CHECKING:
    from pydicom import Dataset, FileDataset


_HEADER_ONLY_BYTES = 4 * 1024 * 1024
_HEADER_CACHE_BYTES = 128 * 1024 * 1024
_PIXEL_TAGS = (0x7FE00010, 0x7FE00008, 0x7FE00009)


class _FrameSource(NamedTuple):
    header: FileDataset
    native_rgb: tuple | None
    inflated: Dataset | None
    payload_bytes: int


def has_lossy_history(dataset) -> bool:
    """PS3.3 C.7.6.1.1.5 applies to the whole instance, even after transcoding."""
    return getattr(dataset, "LossyImageCompression", None) == "01"


def _first_value(value: Any) -> Any:
    from pydicom.multival import MultiValue
    if isinstance(value, (MultiValue, list, tuple)):
        return value[0] if value else None
    return value


def _optional_float(value: Any) -> float | None:
    value = _first_value(value)
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _padding_range(dataset):
    padding = _optional_float(getattr(dataset, "PixelPaddingValue", None))
    if padding is None:
        return None
    limit = _optional_float(getattr(dataset, "PixelPaddingRangeLimit", None))
    return (padding, padding) if limit is None else (min(padding, limit), max(padding, limit))


def _padding_mask(stored_pixels, bounds):
    if bounds is None:
        return None
    lower, upper = bounds
    if lower == upper:
        return stored_pixels == lower
    return (stored_pixels >= lower) & (stored_pixels <= upper)


def stored_padding_mask(stored_pixels: np.ndarray, dataset) -> np.ndarray | None:
    """Identify the inclusive DICOM padding interval before modality rescale."""
    return _padding_mask(stored_pixels, _padding_range(dataset))


def _presentation_window(dataset, samples):
    """A missing VOI on a display image must not select the CT soft tissue window."""
    from isotome_core.image_facts import image_facts
    facts = image_facts(dataset, include_positioner=False)
    if not facts or facts.reason:
        return None
    if facts.kind in ("CR", "DX") and samples is not None and samples.size:
        # Single projection, after rescale and removal of padding. Avoid an
        # extra full-size copy on large detector images.
        values = np.asarray(samples, dtype=np.float32)
        low = float(np.nanmin(values, initial=np.inf))
        high = float(np.nanmax(values, initial=-np.inf))
        if isfinite(low) and isfinite(high) and high > low:
            return WindowLevel((low + high) / 2, max(1., high - low))
    # Preserve 8-bit captures and the relative brightness of different cine
    # frames. An auto range per frame would change the apparent signal.
    bits = int(dataset.BitsStored)
    if dataset.get("ModalityLUTSequence") and not invalid_scalar_rescale(dataset):
        bits = int(dataset.ModalityLUTSequence[0].LUTDescriptor[2])
        if bits not in (8, 16):
            raise ValueError(_msg("viewer.frameLayoutUnsupported"))
        low, high = 0., float((1 << bits) - 1)
    else:
        low = -float(1 << (bits - 1)) if int(dataset.PixelRepresentation) else 0.
        high = low + (1 << bits) - 1
        if transform := linear_rescale(dataset):
            slope, intercept = transform
            low, high = sorted((low * slope + intercept, high * slope + intercept))
    if not isfinite(high - low) or not isfinite(high + low) or high <= low:
        raise ValueError(_msg("pixel.invalidSamples"))
    return WindowLevel((low + high) / 2, max(1., high - low))


def source_voi(dataset, *, numeric_range=False) -> tuple[WindowLevel | None, str]:
    """Return a valid source WC/WW pair and its DICOM window function."""
    if ct_uses_stored_values(dataset) or invalid_scalar_rescale(dataset):
        return None, "LINEAR_EXACT"
    center = _optional_float(getattr(dataset, "WindowCenter", None))
    width = _optional_float(getattr(dataset, "WindowWidth", None))
    function = str(getattr(dataset, "VOILUTFunction", "LINEAR")).strip().upper()
    # Legacy MR data sometimes supplies a fractional width without a
    # function. Preserve its continuous range, since DICOM LINEAR requires w >= 1.
    if numeric_range or ("VOILUTFunction" not in dataset and width is not None
                         and width < 1 and str(dataset.get("Modality", "")).upper() == "MR"):
        function = "LINEAR_EXACT"
    elif function not in ("SIGMOID", "LINEAR_EXACT"):
        function = "LINEAR"
    if (center is None or width is None or not isfinite(center) or not isfinite(width)
            or width <= 0 or (function == "LINEAR" and width < 1)):
        return None, "LINEAR_EXACT"
    return WindowLevel(center, width), function


def source_voi_lut(dataset, *, prefer_lut: bool = False) -> VoiLut | None:
    """Choose a valid grayscale table when the source has no preferred window."""
    sequence = getattr(dataset, "VOILUTSequence", None)
    if not sequence or str(dataset.get("Modality", "")).upper() in {"PT", "PET"}:
        return None
    if (ct_uses_stored_values(dataset) or invalid_scalar_rescale(dataset)
            or (not prefer_lut and source_voi(dataset)[0] is not None)):
        return None
    if str(dataset.get("PhotometricInterpretation", "")).upper() not in {"MONOCHROME1", "MONOCHROME2"}:
        return None
    syntax = getattr(getattr(dataset, "file_meta", None), "TransferSyntaxUID", None)
    little_endian = syntax.is_little_endian if syntax and syntax.is_transfer_syntax else dataset.original_encoding[1]
    for item in sequence:
        try:
            count, first, bits = map(int, item.LUTDescriptor)
            count = count or 65536
            if not (1 <= count <= 65536 and 8 <= bits <= 16 and -32768 <= first <= 65535):
                continue
            data = item.LUTData
            if isinstance(data, bytes):
                # Some 8-bit tables use one padded word per entry (PS3.3 C.11.2.1.1).
                if bits == 8 and len(data) in (count, count + count % 2):
                    values = np.frombuffer(data, dtype=np.uint8, count=count)
                elif len(data) == 2 * count:
                    values = np.frombuffer(data, dtype=">u2" if little_endian is False else "<u2")
                else:
                    continue
            else:
                values = np.atleast_1d(data)
            maximum = (1 << bits) - 1
            if (values.shape != (count,) or values.dtype.kind not in "iu"
                    or values.min() < 0 or values.max() > maximum):
                continue
            gray = values.astype(np.uint32) * 255 // maximum
            return VoiLut(first, gray.astype(np.uint8).tobytes())
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
    return None


def _ct_needs_numeric_window(dataset):
    if str(dataset.get("Modality", "")).upper() != "CT":
        return False
    if is_enhanced_ct(dataset):
        # Enhanced CT VOI is applied before the real-world value mapping.
        return ct_rescale(dataset) is None or str(dataset.get("RescaleType", "")).strip().upper() != "HU"
    return classic_ct_value_meta(dataset).unit != "HU"


def _continuous_width_limit(dataset, source_window):
    if _ct_needs_numeric_window(dataset):
        return min(MR_MINIMUM_WINDOW, source_window.width) if source_window else MR_MINIMUM_WINDOW
    return source_window.width if source_window else None


def _optional_int(value: Any) -> int | None:
    value = _first_value(value)
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_str(value: Any) -> str | None:
    value = _first_value(value)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _float_values(value: Any) -> tuple[float, ...] | None:
    if value is None or isinstance(value, (str, bytes)):
        return None
    try:
        return tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None


def _float_pair(value: Any) -> tuple[float, float] | None:
    values = _float_values(value)
    if values is None or len(values) != 2:
        return None
    return values[0], values[1]


def _float_triplet(value: Any) -> tuple[float, float, float] | None:
    values = _float_values(value)
    if values is None or len(values) != 3:
        return None
    return values[0], values[1], values[2]


def _string_values(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        text = str(value).strip()
        return (text,) if text else ()
    try:
        return tuple(
            text
            for item in value
            if (text := str(item).strip())
        )
    except TypeError:
        text = str(value).strip()
        return (text,) if text else ()


def _suv_unit(suv_type: str | None) -> tuple[str, str]:
    normalized = (suv_type or "BW").strip().upper()
    mapping = {
        "BW": "SUVbw",
        "BSA": "SUVbsa",
        "IBW": "SUVibw",
        "LBM": "SUVlbm",
        "LBMJAMES128": "SUVlbm",
        "LBMJANMA": "SUVlbm",
    }
    return mapping.get(normalized, f"SUV({normalized})"), normalized


def _pet_native_unit(units: str) -> str:
    return {
        "BQML": "Bq/ml",
        "CNTS": "counts",
        "CPS": "counts/s",
        "PCNT": "%",
        "NONE": "",
    }.get(units, units)


def _iter_visible_files(folder: Path):
    for root, dirnames, filenames in os.walk(folder):
        # dirnames 和 os.walk(folder) 返回的对象指向同一块区域。
        # 如果采用 dirnames = xxx 。则下次遍历还会遍历.xx的文件夹。
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            yield Path(root) / filename


def _read_series_dataset(file_path: Path) -> FileDataset | None:
    import pydicom
    try:
        dataset = pydicom.dcmread(file_path, stop_before_pixels=False)
        return dataset
    except Exception:
        return None


def display_rows(pixels, limit=131072):
    """Bound temporary arrays on full-resolution 2D images, including strided views."""
    if pixels.ndim != 2 or pixels.size <= limit:
        yield Ellipsis
        return
    step = max(1, limit // pixels.shape[1])
    for first in range(0, pixels.shape[0], step):
        yield slice(first, first + step)


def _linear_pixels(stored, slope, intercept):
    """Match the float64 DICOM transform, rounding only the final result."""
    if (slope == 1. and stored.dtype.kind in "iu" and stored.itemsize <= 2
            and intercept.is_integer() and abs(intercept) <= 2**24 - 65536):
        # All inputs and all possible sums are exactly representable as float32.
        return np.add(stored, intercept, dtype=np.float32)
    values = np.empty(stored.shape, dtype=np.float32)
    if slope == 1.:
        np.add(stored, intercept, dtype=np.float64, out=values)
    else:
        for rows in display_rows(stored):
            product = np.multiply(stored[rows], slope, dtype=np.float64)
            np.add(product, intercept, dtype=np.float64, out=values[rows])
    return values


class DicomLoader:
    def __init__(self, *, maximum_cache_bytes: int = 64 * 1024 * 1024,
                 maximum_cache_frames: int = 12,
                 color_renderer: Callable[[np.ndarray, FileDataset], np.ndarray] | None = None):
        # A client may transform decoded color using the source profile before
        # quantizing to 8-bit RGB(A). Never pass scalar image data to this hook.
        self._color_renderer = color_renderer
        self._decoded = OrderedDict()
        self._headers = OrderedDict()
        self._maximum_cache_bytes = max(0, int(maximum_cache_bytes))
        self._maximum_cache_frames = max(1, int(maximum_cache_frames))
        self._display_observer: Callable[[np.ndarray], None] | None = None

    @contextmanager
    def observe_display_pixels(self, observer: Callable[[np.ndarray], None]) -> Iterator[None]:
        """Notify this loader's owner of the final scalar plane before windowing.

        The observer may read the shared samples only. Any parallel read must
        finish before the caller publishes the result or reuses the loader.
        Color frames have no scalar plane.
        """
        previous, self._display_observer = self._display_observer, observer
        try:
            yield
        finally:
            self._display_observer = previous

    @property
    def cache_bytes(self) -> int:
        """Decoded pixels only. Enhanced and Deflated source data have a separate budget."""
        return sum(pixels.nbytes + getattr(getattr(header, "_isotome_ct_stored", None), "nbytes", 0)
                   for header, pixels in self._decoded.values())

    def _cache_frame_source(self, source, header, native_rgb, inflated):
        if source in self._headers:
            self._headers.move_to_end(source)
            return
        data = inflated if inflated is not None else header
        size = sum(len(data[tag].value or b"") for tag in _PIXEL_TAGS if tag in data)
        if size > _HEADER_CACHE_BYTES:
            return
        self._headers[source] = _FrameSource(header, native_rgb, inflated, size)
        while (len(self._headers) > 4
               or sum(entry.payload_bytes for entry in self._headers.values()) > _HEADER_CACHE_BYTES):
            self._headers.popitem(last=False)

    def _trim_decoded_cache(self):
        # Keep the current frame even if it exceeds the budget, so adjusting
        # window/level on a large image does not repeatedly decode the file.
        while len(self._decoded) > 1 and (
            len(self._decoded) > self._maximum_cache_frames
            or self.cache_bytes > self._maximum_cache_bytes
        ):
            self._decoded.popitem(last=False)

    def load_a_dicom(
        self,
        instance_path: Path,
        render_request: RenderRequest,
        frame_index: int | None = None,
        pet_series_start: str | None = None,
        *, expected_instance=None,
    ) -> DicomLoadResult | None:
        dataset, pixels = self.read_frame(instance_path, frame_index, expected_instance=expected_instance)

        return self.load_dataset(
            dataset=dataset,
            target_window=render_request.window,
            inverted=render_request.inverted,
            preferred_unit=getattr(render_request, "value_unit", None),
            prefer_voi_lut=getattr(render_request, "prefer_voi_lut", False),
            modality_pixels=pixels,
            pet_series_start=pet_series_start,
        )

    def read_frame(self, instance_path, frame_index=None, *, expected_instance=None):
        from isotome_core.source_identity import FileRevision
        # bools and floats can alias integer keys in a populated frame cache.
        if frame_index is not None and (isinstance(frame_index, bool)
                                        or not isinstance(frame_index, (int, np.integer)) or frame_index < 0):
            raise ValueError(_msg("viewer.frameLayoutUnsupported"))
        check_render_cancelled()
        # Use the scan only to plan I/O. Always check the live revision below.
        # Share one handle only when its file ID can be matched to the path.
        hint = getattr(expected_instance, "source_revision", None)
        if isinstance(hint, FileRevision):
            share_handle = (hint.inode and hint.size > _HEADER_ONLY_BYTES
                            and getattr(expected_instance, "image_facts", None) is not None
                            and (*hint, frame_index) not in self._decoded)
        else:
            info = instance_path.stat()
            share_handle = info.st_ino and info.st_size > _HEADER_ONLY_BYTES
        if share_handle:
            with instance_path.open("rb") as stream:
                return self._read_frame(instance_path, frame_index, expected_instance, stream)
        return self._read_frame(instance_path, frame_index, expected_instance, None)

    def _read_frame(self, instance_path, frame_index, expected_instance, stream):
        import pydicom
        from isotome_core.enhanced_frames import frame_metadata, is_enhanced_image
        from isotome_core.pixel_codecs import decode_pixels, native_rgb_layout, read_pixel_source
        from isotome_core.source_identity import check_frame_identity, check_source_revision, file_revision

        source = file_revision(instance_path, stream=stream)
        check_render_cancelled()
        if expected_instance is not None:
            if expected_instance.path != instance_path or expected_instance.frame_index != frame_index:
                raise ValueError(_msg("results.changedSource"))
            check_source_revision(expected_instance, source)
        key = (*source, frame_index)
        if key not in self._decoded:
            from isotome_core.color_image import is_color
            cached = self._headers.get(source)
            read_from = stream if stream is not None else instance_path
            header_only = source.size > _HEADER_ONLY_BYTES
            if cached is None:
                # Ordinary CT and MR slices fit in a single read. Probe only the
                # header of larger objects so multiframe decoding stays bounded.
                native_rgb = None
                header, inflated = read_pixel_source(read_from, stop_before_pixels=header_only)
                check_render_cancelled()
            else:
                header, native_rgb, inflated = cached.header, cached.native_rgb, cached.inflated
            enhanced = is_enhanced_image(header)
            if enhanced:
                if cached is None and inflated is None and header_only and source.size <= 64 * 1024 * 1024:
                    header = pydicom.dcmread(instance_path)
                dataset = frame_metadata(header, frame_index)
                pixels = self.rescale_pixels(decode_pixels(header if "PixelData" in header else instance_path,
                                                        header=header,
                                                        index=frame_index), dataset)
            else:
                from isotome_core.ordinary_frames import check_frame_index
                from isotome_core.image_facts import check_presentation
                facts = check_presentation(header, frame_index=frame_index)
                check_frame_index(header, frame_index, facts=facts)
                if inflated is not None:
                    if cached is None and frame_index is not None:
                        # Copy the mapping, not the pixels, so detached metadata
                        # cannot keep an evicted multi-frame source alive.
                        inflated = header[:]
                        inflated.file_meta = header.file_meta
                    read_from = inflated
                if is_color(header):
                    if stream is not None and cached is None and header_only and facts and inflated is None:
                        native_rgb = native_rgb_layout(stream, header, source.size)
                    check_render_cancelled()
                    pixels = decode_pixels(read_from, header=header, native_rgb=native_rgb if stream else None,
                                           index=int(frame_index) if frame_index is not None else 0)
                elif frame_index is not None:
                    stored = decode_pixels(read_from, header=header, index=int(frame_index))
                    pixels = self.rescale_pixels(stored, header)
                else:
                    full = header if "PixelData" in header else pydicom.dcmread(instance_path)
                    pixels = self.to_modality_pixels(full)
                    if full is not header and "RealWorldValueMappingSequence" in full:
                        if hasattr(full, "_isotome_ct_stored"):
                            header._isotome_ct_stored = full._isotome_ct_stored
                        if hasattr(full, "_isotome_pet_stored_range"):
                            header._isotome_pet_stored_range = full._isotome_pet_stored_range
                # Frame metadata must never pin the source pixel payload.
                for tag in _PIXEL_TAGS:
                    if tag in header:
                        del header[tag]
                dataset = header
                if frame_index is not None:
                    dataset = header.copy()
                    dataset._voxplane_frame_index = frame_index
            validate_ct_dataset(dataset)
            from isotome_core.image_facts import presentation_header
            validate_mr_dataset(presentation_header(dataset))
            check_render_cancelled()
            if file_revision(instance_path, stream=stream) != source:
                raise ValueError(_msg("results.changedSource"))
            check_render_cancelled()
            if enhanced or frame_index is not None:
                self._cache_frame_source(source, header, native_rgb, inflated)
            self._decoded[key] = (dataset, pixels)
            self._trim_decoded_cache()
        self._decoded.move_to_end(key)
        if expected_instance is not None and expected_instance.source_revision is None:
            check_frame_identity(expected_instance, self._decoded[key][0])
        return self._decoded[key]

    def load_dataset(
        self,
        dataset: FileDataset,
        target_window: WindowLevel | None,
        inverted: bool,
        preferred_unit: str | None = None,
        modality_pixels: np.ndarray | None = None,
        pet_series_start: str | None = None,
        prefer_voi_lut: bool = False,
    ) -> DicomLoadResult:
        """Load one source DICOM frame and prepare its display result."""
        from isotome_core.image_facts import check_presentation, presentation_header
        facts = check_presentation(dataset)
        if facts and facts.frame_count > 1 and modality_pixels is None:
            raise ValueError(_msg("viewer.frameLayoutUnsupported"))
        dataset = presentation_header(dataset)
        from isotome_core.color_image import is_color, color_pixels
        if is_color(dataset):
            if modality_pixels is None:
                from isotome_core.pixel_codecs import decode_pixels
                modality_pixels = decode_pixels(dataset, index=0)
            render = self._color_renderer if self._color_renderer is not None else color_pixels
            return DicomLoadResult(window=WindowLevel(127.5, 255), inverted=False,
                image=render(modality_pixels, dataset), modality_pixel=None,
                instance_meta=self.extract_instance_meta(dataset),
                pixel_value_meta=PixelValueMeta(quantification="color", unit_id="color"))
        validate_ct_dataset(dataset)
        validate_mr_dataset(dataset)
        if modality_pixels is None:
            modality_pixels = self.to_modality_pixels(dataset)
        if modality_pixels.ndim != 2:
            if int(getattr(dataset, "SamplesPerPixel", 1)) > 1:
                raise ValueError(_msg("viewer.colorUnsupported"))
            raise ValueError(_msg("viewer.frameLayoutUnsupported"))

        display_pixels, pixel_value_meta, value_scale = (
            self.to_display_values(
                dataset,
                modality_pixels,
                preferred_unit=preferred_unit,
                pet_series_start=pet_series_start,
            )
        )
        if self._display_observer is not None:
            self._display_observer(display_pixels)
        modality = (
            _optional_str(getattr(dataset, "Modality", None)) or ""
        ).upper()
        minimum_width = (
            0.01
            if pixel_value_meta.is_suv
            else 0.001
            if modality in ("PT", "MR")
            else 1.0
        )
        effective_target_window = target_window
        if (
            modality == "PT"
            and preferred_unit
            and pixel_value_meta.unit_id != preferred_unit
        ):
            # A requested quantitative unit can become unavailable on a
            # later slice. Recompute a truthful source-domain range instead
            # of applying an SUV-scale upper limit to Bq/ml values.
            effective_target_window = None
        # CT VOI and supplemental palette use the source modality/stored domains.
        from isotome_core.ct_display import supplemental_overlay, composite_palette
        from isotome_core.display_mapping import source_palette
        ct_source = modality == "CT" and is_enhanced_ct(dataset)
        separate_window = ct_source or pixel_value_meta.ct_unit_basis == "rwvm"
        window_pixels = modality_pixels if separate_window else display_pixels
        overlay = supplemental_overlay(dataset, modality_pixels) if ct_source else None
        effective_window = self.resolve_window(
            dataset=dataset,
            target_window=effective_target_window,
            modality_pixels=window_pixels,
            pixel_value_meta=pixel_value_meta,
            value_scale=value_scale,
        )
        source_window = None
        if facts:
            source_window = effective_window if effective_target_window is None else self.resolve_window(
                dataset, None, window_pixels, pixel_value_meta, value_scale)
        instance_meta = self.extract_instance_meta(dataset)
        image = self.apply_window(
            modality_pixels=window_pixels,
            target_window=effective_window,
            inverted=inverted if modality == "PT" else instance_meta.grayscale_inverted(inverted),
            minimum_width=instance_meta.minimum_window_width(minimum_width),
            voi_lut_function=instance_meta.voi_lut_function,
            voi_lut=instance_meta.voi_lut if effective_target_window is None or prefer_voi_lut else None,
        )

        return DicomLoadResult(
            window=effective_window,
            source_window=source_window,
            inverted=inverted,
            image=composite_palette(image, overlay),
            window_pixels=window_pixels if separate_window else None,
            supplemental_overlay=overlay,
            source_palette=source_palette(dataset) if ct_source else None,
            modality_pixel=display_pixels,
            source_pixels=modality_pixels if modality == "PT" else None,
            instance_meta=instance_meta,
            pixel_value_meta=pixel_value_meta,
        )

    @staticmethod
    def to_modality_pixels(dataset: FileDataset) -> np.ndarray:
        """Convert a single image. Use read_frame(path, index) for ordinary clips."""
        from isotome_core.image_facts import check_presentation, presentation_header
        facts = check_presentation(dataset)
        if facts and facts.frame_count > 1:
            raise ValueError(_msg("viewer.frameLayoutUnsupported"))
        dataset = presentation_header(dataset)
        validate_ct_dataset(dataset)
        validate_mr_dataset(dataset)
        from isotome_core.pixel_codecs import decode_pixels
        stored = np.asarray(decode_pixels(dataset))
        return DicomLoader.rescale_pixels(stored, dataset)

    @staticmethod
    def rescale_pixels(stored: np.ndarray, dataset: FileDataset) -> np.ndarray:
        from isotome_core.image_facts import presentation_header
        dataset = presentation_header(dataset)
        from isotome_core.color_image import is_color
        if is_color(dataset):
            return np.ascontiguousarray(stored)
        bounds = _padding_range(dataset)
        # RWVM and supplemental palettes address stored samples, independently
        # of rescale. Keep exact signed integers only for frames needing them.
        modality = str(dataset.get("Modality", "")).upper()
        if modality == "CT" and (dataset.get("RealWorldValueMappingSequence")
                                 or (is_enhanced_ct(dataset) and dataset.get("PixelPresentation") == "COLOR")):
            dataset._isotome_ct_stored = stored.copy()
        pet_range = modality == "PT" and bool(dataset.get("RealWorldValueMappingSequence"))
        lower, upper = float("inf"), float("-inf")
        use_stored = ct_uses_stored_values(dataset) or invalid_scalar_rescale(dataset)
        transform = None if use_stored else linear_rescale(dataset)
        with np.errstate(over="ignore", invalid="ignore"):
            if transform is not None:
                values = _linear_pixels(stored, *transform)
            else:
                # Preserve LUT precedence and unsupported-transform handling.
                transformed = stored if use_stored else apply_modality_transform(stored, dataset)
                values = np.asarray(transformed, dtype=np.float32)
        if bounds is not None and (not values.flags.writeable or np.may_share_memory(values, stored)):
            values = values.copy()
        # Untransformed integer samples are always finite. Avoid scanning
        # all pixels again on ordinary display-only images and clips.
        validate = not use_stored and (transform is not None or stored.dtype.kind not in "iu")
        if validate and transform is not None and stored.dtype.kind in "iu" and stored.itemsize <= 2:
            # Bound every possible input before skipping the extra image pass.
            # 2**127 leaves nearly a factor of two for rounding below float32 max.
            slope, intercept = transform
            validate = abs(slope) * 65536 + abs(intercept) > 2.0 ** 127
        if validate or pet_range or bounds is not None:
            for rows in display_rows(values):
                block, raw = values[rows], stored[rows]
                mask = _padding_mask(raw, bounds)
                if validate:
                    # Only source padding may create non-finite modality values.
                    invalid = ~np.isfinite(block)
                    if mask is not None:
                        invalid &= ~mask
                    if invalid.any():
                        raise ValueError(_msg("ct.invalidSamples" if modality == "CT" else "pixel.invalidSamples"))
                if mask is not None:
                    block[mask] = np.nan
                if pet_range:
                    # RWVM bounds describe stored samples and exclude padding.
                    valid = raw if mask is None else raw[~mask]
                    if valid.size:
                        lower, upper = min(lower, float(valid.min())), max(upper, float(valid.max()))
        if pet_range:
            dataset._isotome_pet_stored_range = (lower, upper) if lower <= upper else None
        return np.ascontiguousarray(values, dtype=np.float32)

    _padding_mask = staticmethod(stored_padding_mask)

    @staticmethod
    def to_display_values(
        dataset: FileDataset,
        modality_pixels: np.ndarray,
        *,
        preferred_unit: str | None = None,
        pet_series_start: str | None = None,
    ) -> tuple[np.ndarray, PixelValueMeta, float]:
        from isotome_core.image_facts import image_facts
        if image_facts(dataset) is not None:
            return modality_pixels, PixelValueMeta(unit="a.u.", unit_id="display", quantification="display"), 1.0
        modality = (_optional_str(getattr(dataset, "Modality", None)) or "").upper()
        if modality == "CT":
            if is_enhanced_ct(dataset) or dataset.get("RealWorldValueMappingSequence"):
                from isotome_core.ct_display import quantitative_values
                values, meta = quantitative_values(dataset, modality_pixels)
                return values, meta, 1.0
            return modality_pixels, classic_ct_value_meta(dataset), 1.0
        if invalid_scalar_rescale(dataset):
            # Keep browsing possible. Never promote stored integers to
            # declared physical units. PET RWVM is independently calibrated.
            raw = PixelUnitOption("source", "a.u.", "a.u.", 1.0)
            options = (raw,)
            if modality == "PT":
                mapped = DicomLoader._pet_rwvm_options(dataset, "", None, pet_series_start)
                if mapped:
                    options = (*mapped[:-1], raw)
                    option = next((o for o in options if o.unit_id == preferred_unit), options[0])
                    if option is not raw:
                        values = option.convert_source(modality_pixels)
                        meta = DicomLoader.pet_rwvm_value_meta("", option, options)
                        return values, meta, option.scale_from_source
            return modality_pixels, PixelValueMeta(
                unit="a.u.", unit_id="source", quantification="unavailable",
                warning=_msg("pixel.invalidRescale"), unit_options=options if modality == "PT" else ()), 1.0
        if modality == "MR":
            lut = dataset.get("ModalityLUTSequence")
            source_unit = _optional_str(lut[0].get("ModalityLUTType") if lut else dataset.get("RescaleType"))
            unit = fallback_unit(dataset) or "a.u."
            return modality_pixels, PixelValueMeta(unit=unit, source_unit=source_unit), 1.0
        if modality != "PT":
            unit = fallback_unit(dataset)
            return modality_pixels, PixelValueMeta(unit=unit, source_unit=unit or None), 1.0

        units = (_optional_str(getattr(dataset, "Units", None)) or "").upper()
        suv_type = _optional_str(getattr(dataset, "SUVType", None))
        rwvm_options = DicomLoader._pet_rwvm_options(dataset, units, suv_type, pet_series_start)
        if rwvm_options:
            native = rwvm_options[-1]
            default = (native if units == "GML" or (units == "BQML" and rwvm_options[0].unit_id != "suvbw")
                       else rwvm_options[0])
            option = next((item for item in rwvm_options if item.unit_id == preferred_unit), default)
            values = np.ascontiguousarray(option.convert_source(modality_pixels), dtype=np.float32)
            meta = DicomLoader.pet_rwvm_value_meta(units, option, rwvm_options)
            if units == "BQML" and not any(o.unit_id == "suvbw" for o in rwvm_options):
                # A valid activity mapping does not make an ambiguous dose reliable.
                from dataclasses import replace
                _, warning = DicomLoader._suvbw_scale(dataset, pet_series_start)
                if warning:
                    meta = replace(meta, warning=warning, quantification="unavailable")
            return values, meta, option.scale_from_source

        if units == "GML":
            unit, normalized_type = _suv_unit(suv_type)
            option = PixelUnitOption(
                unit_id=f"suv-{normalized_type.casefold()}",
                label=f"{'cm²/ml' if normalized_type == 'BSA' else 'g/ml'} ({unit})",
                unit=unit,
                scale_from_source=1.0,
            )
            return modality_pixels, PixelValueMeta(
                unit=unit,
                suv_type=normalized_type,
                source_unit=units,
                warning=_msg("pet.nonzeroIntercept") if float(dataset.RescaleIntercept) != 0 else None,
                quantification="native",
                unit_id=option.unit_id,
                unit_options=(option,),
            ), 1.0

        if units == "BQML":
            scale, warning = DicomLoader._suvbw_scale(dataset, pet_series_start)
            options = (
                PixelUnitOption(
                    unit_id="source",
                    label="Source (BQML)",
                    unit="Bq/ml",
                    scale_from_source=1.0,
                ),
                PixelUnitOption(
                    unit_id="kbqml",
                    label="kBq/ml",
                    unit="kBq/ml",
                    scale_from_source=0.001,
                ),
                PixelUnitOption(
                    unit_id="suvbw",
                    label="g/ml (SUVbw)",
                    unit="SUVbw",
                    scale_from_source=scale or 1.0,
                    available=scale is not None,
                    warning=warning,
                ),
            )
            available = {
                option.unit_id: option
                for option in options
                if option.available
            }
            default_unit_id = "suvbw" if scale is not None else "source"
            option = available.get(preferred_unit or "") or available[
                default_unit_id
            ]
            values = np.ascontiguousarray(
                modality_pixels * option.scale_from_source,
                dtype=np.float32,
            )
            is_suvbw = option.unit_id == "suvbw"
            return values, PixelValueMeta(
                unit=option.unit,
                suv_type="BW" if is_suvbw else None,
                source_unit=units,
                quantification=(
                    "derived"
                    if is_suvbw
                    else "unavailable"
                    if scale is None
                    else "native"
                ),
                warning=warning if scale is None else None,
                unit_id=option.unit_id,
                scale_from_source=option.scale_from_source,
                unit_options=options,
            ), option.scale_from_source

        warning = None
        quantification = "native"
        if not units:
            quantification = "unavailable"
            warning = _msg('text.0062')
        native_unit = _pet_native_unit(units)
        option = PixelUnitOption(
            unit_id="source",
            label=f"Source ({units})" if units else "Source",
            unit=native_unit,
            scale_from_source=1.0,
        )
        return modality_pixels, PixelValueMeta(
            unit=native_unit,
            source_unit=units or None,
            quantification=quantification,
            warning=warning,
            unit_id=option.unit_id,
            unit_options=(option,),
        ), 1.0

    @staticmethod
    def _pet_rwvm_options(dataset: FileDataset, units: str, suv_type: str | None,
                          pet_series_start: str | None) -> tuple[PixelUnitOption, ...]:
        if not dataset.get("RealWorldValueMappingSequence"):
            return ()
        from isotome_core.pet_quantification import build_pet_quantification_context

        context = build_pet_quantification_context(dataset, series_reference=pet_series_start,
            stored_range=getattr(dataset, "_isotome_pet_stored_range", None))
        explicit_units = {unit for unit, mapping in context.mappings.items()
                          if mapping.provenance == "Real World Value Mapping"}
        if context.support_status == "unsupported" or not explicit_units.intersection({"BQML", "kBqml", "SUVbw"}):
            return ()
        options = []
        for unit_id, unit in (("suvbw", "SUVbw"), ("kbqml", "kBq/ml")):
            if units == "GML" and unit_id == "suvbw" and unit not in explicit_units:
                continue  # A native or computed SUV is not an additional declared mapping.
            mapping = context.mapping_for(unit_id)
            if mapping is not None and mapping.scale != 0 and isfinite(mapping.scale) and isfinite(mapping.offset):
                options.append(PixelUnitOption(unit_id, mapping.label, unit, mapping.scale,
                                               offset_from_source=mapping.offset))
        if not options:
            return ()
        if units == "GML":
            unit, native_type = _suv_unit(suv_type)
            options.append(PixelUnitOption(f"suv-{native_type.casefold()}",
                f"{'cm²/ml' if native_type == 'BSA' else 'g/ml'} ({unit})", unit, 1.0))
        else:
            options.append(PixelUnitOption("source", f"Source ({units})" if units else "Source",
                                           _pet_native_unit(units), 1.0))
        return tuple(options)

    @staticmethod
    def pet_rwvm_value_meta(units: str, option: PixelUnitOption,
                            options: tuple[PixelUnitOption, ...]) -> PixelValueMeta:
        native_suv = option.unit_id.removeprefix("suv-").upper() if option.unit_id.startswith("suv-") else None
        return PixelValueMeta(unit=option.unit, source_unit=units or None,
            suv_type="BW" if option.unit_id == "suvbw" else native_suv,
            quantification="native" if option.unit_id == "source" or native_suv else "derived",
            unit_id=option.unit_id, scale_from_source=option.scale_from_source,
            unit_options=options, offset_from_source=option.offset_from_source, has_pet_rwvm=True)

    @staticmethod
    def _suvbw_scale(
        dataset: FileDataset,
        pet_series_start: str | None,
    ) -> tuple[float | None, str | None]:
        calibration = linear_rescale(dataset)
        if calibration is None:
            return None, _msg('text.0063')
        if calibration[1] != 0:
            return None, _msg("pet.nonzeroIntercept")

        weight = safe_float(getattr(dataset, "PatientWeight", None))
        if weight is None or weight <= 0:
            return None, _msg("text.0067")
        dose = pet_dose(dataset, pet_series_start)
        if dose.bq is None:
            return None, dose.warning

        scale = weight * 1000.0 / dose.bq
        if scale <= 0 or not pet_mapping_representable(dataset, scale):
            return None, _msg('text.0075')
        return scale, None

    @staticmethod
    def resolve_window(
        dataset: FileDataset,
        target_window: WindowLevel | None,
        modality_pixels: np.ndarray | None = None,
        pixel_value_meta: PixelValueMeta | None = None,
        value_scale: float = 1.0,
    ) -> WindowLevel:
        modality = (_optional_str(getattr(dataset, "Modality", None)) or "").upper()
        minimum_width = (
            0.01
            if pixel_value_meta is not None and pixel_value_meta.is_suv
            else 0.001
            if modality in ("PT", "MR")
            else 1.0
        )
        source_window, function = source_voi(dataset, numeric_range=modality == "PT")
        if function == "LINEAR":
            minimum_width = max(minimum_width, 1.0)
        elif modality != "PT":
            minimum_width = min(minimum_width, _continuous_width_limit(dataset, source_window) or minimum_width)
        if target_window is not None:
            if modality == "PT":
                upper = max(
                    float(target_window.center)
                    + float(target_window.width) / 2.0,
                    minimum_width,
                )
                return WindowLevel(center=upper / 2.0, width=upper)
            return DicomLoader.normalize_window(
                target_window,
                minimum_width=minimum_width,
            )

        if source_window is not None:
            center, width = source_window.center, source_window.width
            if modality == "PT" and value_scale > 0:
                upper = (center + width / 2.0) * value_scale
                if pixel_value_meta is not None:
                    upper += pixel_value_meta.offset_from_source
                if isfinite(upper) and upper > minimum_width:
                    return WindowLevel(
                        center=upper / 2.0,
                        width=upper,
                    )
            elif modality != "PT":
                return DicomLoader.normalize_window(
                    WindowLevel(center=center, width=width),
                    minimum_width=minimum_width,
                )

        if modality == "PT":
            if pixel_value_meta is not None and pixel_value_meta.is_suv:
                return WindowLevel(center=2.5, width=5.0)
            finite = (
                modality_pixels[np.isfinite(modality_pixels)]
                if modality_pixels is not None
                else np.asarray([], dtype=np.float32)
            )
            if finite.size:
                high = float(np.percentile(finite, 99.5))
                if isfinite(high) and high > minimum_width:
                    return WindowLevel(
                        center=high / 2.0,
                        width=high,
                    )
                maximum = float(np.max(finite))
                if isfinite(maximum) and maximum > 0:
                    upper = max(maximum, minimum_width)
                    return WindowLevel(center=upper / 2.0, width=upper)
            # An all-padding PET frame still uses the PET intensity model.
            # Falling through to CT's 40/400 default would expose a negative
            # lower bound and misleading WL/WW semantics.
            return WindowLevel(center=0.5, width=1.0)

        if modality == "MR" or _ct_needs_numeric_window(dataset):
            return automatic_mr_window(modality_pixels if modality_pixels is not None else np.array([]))

        presentation = _presentation_window(dataset, modality_pixels)
        if presentation is not None:
            return presentation
        if modality != "CT" and modality_pixels is not None:
            return automatic_mr_window(modality_pixels)
        return DicomLoader.normalize_window(
            WindowLevel(center=40.0, width=400.0),
            minimum_width=minimum_width,
        )

    @staticmethod
    def normalize_window(
        window: WindowLevel,
        *,
        minimum_width: float = 1.0,
    ) -> WindowLevel:
        return WindowLevel(
            center=float(window.center),
            width=max(float(window.width), minimum_width),
        )

    @staticmethod
    def apply_window(
        modality_pixels: np.ndarray,
        target_window: WindowLevel,
        inverted: bool,
        minimum_width: float = 1.0,
        *,
        voi_lut_function: str = "LINEAR_EXACT",
        voi_lut: VoiLut | None = None,
    ) -> np.ndarray:
        """Window any modality-valued 2D array, source stack or MPR plane."""
        if voi_lut is not None:
            return voi_lut.apply(modality_pixels, inverted)
        effective_window = DicomLoader.normalize_window(
            target_window,
            minimum_width=minimum_width,
        )
        window_center = effective_window.center
        window_width = effective_window.width

        pixels = np.asarray(modality_pixels)
        output = np.empty(pixels.shape, dtype=np.uint8)
        for rows in display_rows(pixels):
            # Always allocate the working copy before any in-place operation.
            # Preserve double precision and the order of rounding for narrow VOI.
            block = pixels[rows]
            values = np.asarray(np.subtract(block, window_center, dtype=np.float64))
            valid = np.isfinite(block)
            if voi_lut_function == "LINEAR" and window_width <= 1:
                output[rows] = (((values > -0.5) ^ inverted) & valid) * np.uint8(255)
                continue
            if voi_lut_function == "SIGMOID":
                values *= 4 if inverted else -4
                values /= window_width
                np.clip(values, -80, 80, out=values)
                np.exp(values, out=values)
                values += 1.
                np.divide(255., values, out=values)
            else:
                span = window_width
                if voi_lut_function == "LINEAR":
                    span -= 1
                    values += 0.5
                if inverted:
                    np.subtract(span / 2, values, out=values)
                else:
                    values += span / 2
                np.clip(values, 0., span, out=values)
                values *= 255
                values /= span
            values[~valid] = 0
            output[rows] = values
        return np.ascontiguousarray(output)

    @staticmethod
    def extract_instance_meta(
        dataset: FileDataset,
    ) -> InstanceDisplayMeta:
        radiopharmaceutical = radiopharmaceutical_item(dataset)
        window, function = source_voi(dataset)
        # PET's viewer range is rebuilt in the selected unit from zero to
        # an upper bound. It is independent of the source VOI shape.
        if str(getattr(dataset, "Modality", "")).upper() == "PT":
            window, function = None, "LINEAR_EXACT"
        return InstanceDisplayMeta(
            lossy_history=has_lossy_history(dataset),
            voi_lut_function=function,
            voi_lut=source_voi_lut(dataset),
            continuous_width_limit=_continuous_width_limit(dataset, window),
            mr_parameters=read_mr_parameters(dataset),
            frame_index=getattr(dataset, "_voxplane_frame_index", None),
            photometric_interpretation=str(getattr(dataset, "PhotometricInterpretation", "")),
            instance_number=_optional_int(
                getattr(dataset, "InstanceNumber", None)
            ),
            sop_instance_uid=_optional_str(
                getattr(dataset, "SOPInstanceUID", None)
            ),
            manufacturer=_optional_str(
                getattr(dataset, "Manufacturer", None)
            ),
            kvp=_optional_float(getattr(dataset, "KVP", None)),
            tube_current_ma=_optional_float(
                getattr(dataset, "_voxplane_tube_current_ma", getattr(dataset, "XRayTubeCurrent", None))
            ),
            slice_thickness=_optional_float(
                getattr(dataset, "SliceThickness", None)
            ),
            rows=_optional_int(getattr(dataset, "Rows", None)),
            columns=_optional_int(getattr(dataset, "Columns", None)),
            pixel_spacing=_float_pair(
                getattr(dataset, "PixelSpacing", None),
            ),
            image_position=_float_triplet(
                getattr(dataset, "ImagePositionPatient", None),
            ),
            slice_location=_optional_float(
                getattr(dataset, "SliceLocation", None)
            ),
            radiopharmaceutical=(
                _optional_str(
                    getattr(
                        radiopharmaceutical,
                        "Radiopharmaceutical",
                        None,
                    )
                )
                if radiopharmaceutical is not None
                else None
            ),
            pet_units=_optional_str(getattr(dataset, "Units", None)),
            suv_type=_optional_str(getattr(dataset, "SUVType", None)),
            decay_correction=_optional_str(
                getattr(dataset, "DecayCorrection", None)
            ),
            corrected_image=_string_values(
                getattr(dataset, "CorrectedImage", None)
            ),
        )
