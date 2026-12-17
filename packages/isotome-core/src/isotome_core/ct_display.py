"""Supplemental CT color uses stored values; measurements use real-world values.

The grayscale VOI pipeline remains in the modality-rescaled domain. Palette
pixels never pass through windowing, inversion, or a user pseudocolor map.
"""
import numpy as np

from isotome_core.ct import classic_ct_value_meta, ct_rescale, ct_rescale_unit, uncalibrated_ct_values
from isotome_core.enhanced_frames import is_enhanced_ct
from isotome_core.pixel_calibration import mapping_unit
from isotome_core.model.dicom_types import PixelValueMeta


def palette_lut(dataset):
    channels = []
    descriptor = None
    little = getattr(dataset, '_voxplane_little_endian', True)
    for name in ('Red', 'Green', 'Blue'):
        current = tuple(int(v) for v in getattr(dataset, name+'PaletteColorLookupTableDescriptor'))
        if len(current) != 3 or current[2] not in (8, 16):
            raise ValueError('Invalid supplemental palette descriptor')
        if descriptor is not None and current != descriptor:
            raise ValueError('Inconsistent supplemental palette descriptors')
        descriptor = current
        count, _, bits = current
        count = count or 65536
        data = getattr(dataset, name+'PaletteColorLookupTableData')
        # OW may store 8-bit entries in 16-bit words or pack them into bytes.
        if len(data) == count * 2:
            values = np.frombuffer(data, dtype='<u2' if little else '>u2')
        elif bits == 8 and len(data) == count + count % 2:
            values = np.frombuffer(data, dtype='u1')[:count]
        else:
            raise ValueError('Invalid supplemental palette length')
        if np.any(values > (1 << bits)-1):
            raise ValueError('Palette entries exceed descriptor precision')
        channels.append(np.rint(values.astype(float)*255/((1 << bits)-1)).astype(np.uint8))
    return descriptor[1], np.stack(channels, axis=-1)


def stored_values(dataset, modality_pixels):
    raw = getattr(dataset, "_isotome_ct_stored", None)
    if raw is not None and raw.shape == modality_pixels.shape:
        return np.where(np.isfinite(modality_pixels), raw.astype(np.float64), np.nan)
    calibration = ct_rescale(dataset)
    if calibration is None:
        return modality_pixels
    slope, intercept = calibration
    return np.rint((modality_pixels.astype(np.float64) - intercept) / slope)


def supplemental_overlay(dataset, modality_pixels):
    if str(getattr(dataset, 'PixelPresentation', 'MONOCHROME')).strip().upper() != 'COLOR':
        return None
    first, lut = palette_lut(dataset)
    stored = np.rint(stored_values(dataset, modality_pixels))
    valid = np.isfinite(stored)
    indices = np.clip(np.where(valid, stored-first, 0), 0, len(lut)-1).astype(np.int64)
    overlay = np.empty((*stored.shape, 4), np.uint8)
    overlay[..., :3] = lut[indices]
    overlay[..., 3] = np.where(valid & (stored >= first), 255, 0)
    return overlay


def composite_palette(image, overlay):
    if overlay is None:
        return image
    rgb = np.repeat(image[..., None], 3, axis=-1) if image.ndim == 2 else image[..., :3].copy()
    return np.ascontiguousarray(np.where(overlay[..., 3:4] != 0, overlay[..., :3], rgb))


def quantitative_values(dataset, modality_pixels):
    # Real-world and display calibrations both start at the stored samples.
    classic = None if is_enhanced_ct(dataset) else classic_ct_value_meta(dataset)
    if classic and classic.unit == "HU":
        return modality_pixels, classic
    calibrated = ct_rescale(dataset) is not None
    source = str(getattr(dataset, 'RescaleType', '') or '').strip()
    unit = ct_rescale_unit(source)
    if (calibrated and source.upper() == 'HU'
            and str(getattr(dataset, 'PixelPresentation', 'MONOCHROME')).strip().upper() == 'MONOCHROME'):
        return modality_pixels, PixelValueMeta(unit='HU', source_unit=source, ct_unit_basis='explicit')
    mappings = getattr(dataset, 'RealWorldValueMappingSequence', ())
    if len(mappings) == 1:
        mapping = mappings[0]
        try:
            code = mapping_unit(mapping)
            if code is None or "RealWorldValueLUTData" in mapping:
                raise ValueError()
            scheme, token = code
            if scheme == "UCUM":
                unit = token
            elif scheme == "DCM" and token in ("129320", "129321"):
                unit = {"129320": "Z_EFF", "129321": "HU_MOD"}[token]
            else:
                # Unverified free-text CodeMeaning cannot establish HU or any
                # other calibrated unit. Preserve its coded identity instead.
                unit = f"{scheme} {token}"
            slope, intercept = float(mapping.RealWorldValueSlope), float(mapping.RealWorldValueIntercept)
            first, last = float(mapping.RealWorldValueFirstValueMapped), float(mapping.RealWorldValueLastValueMapped)
            if not unit or not np.isfinite([slope, intercept, first, last]).all() or slope == 0 or last < first:
                raise ValueError()
            stored = stored_values(dataset, modality_pixels)
            mask = (stored >= first) & (stored <= last)
            with np.errstate(over="ignore", invalid="ignore"):
                values = np.where(mask, stored*slope+intercept, np.nan).astype(np.float32)
            if np.any(mask & ~np.isfinite(values)):
                raise ValueError()
            return np.ascontiguousarray(values), PixelValueMeta(
                unit=unit, source_unit=source, quantification='real-world', ct_unit_basis='rwvm')
        except (AttributeError, TypeError, ValueError, OverflowError):
            # Never choose an arbitrary mapping or pretend an unhandled LUT is linear.
            unit = ct_rescale_unit(source)
    from isotome_core.messages import message
    if classic:
        from dataclasses import replace
        if mappings and not classic.warning:
            classic = replace(classic, warning=message("ct.mappingUnavailable"))
        return modality_pixels, classic
    if not calibrated:
        return modality_pixels, uncalibrated_ct_values()
    warning = None
    basis = "unspecified" if unit == "a.u." else "explicit"
    if not source:
        basis, warning = "missing", message("ct.unitUnknown")
    elif (tuple(dataset.get("FrameType", ()))[:1] == ("ORIGINAL",)
          and "LOCALIZER" not in dataset.FrameType and dataset.get("MultienergyCTAcquisition", "NO") == "NO"
          and source.upper() != "HU"):
        basis, warning = "conflict", message("ct.unitConflict")
    if mappings:
        warning = message("ct.mappingUnavailable")
    return modality_pixels, PixelValueMeta(unit=unit, source_unit=source, ct_unit_basis=basis, warning=warning)
