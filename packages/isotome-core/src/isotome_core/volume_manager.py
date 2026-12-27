from __future__ import annotations
from isotome_core.messages import message as _msg

import logging
from dataclasses import dataclass, replace
from collections import OrderedDict
from hashlib import sha256
from math import isclose
from pathlib import Path

import numpy as np

from isotome_core.ct import ct_volume_domain, volume_domain
from isotome_core.pixel_calibration import fallback_calibration, invalid_scalar_rescale, scalar_domain_issue
from isotome_core.dicom_loader import DicomLoader, has_lossy_history, source_voi
from isotome_core.render_cancellation import check_render_cancelled
from isotome_core.source_identity import FileRevision, check_source_revision, file_revision, require_consistent_series
from isotome_core.pet_grid import PetGridPlan, plan_pet_grid, resample_pet_planes
from isotome_core.model import (
    DicomInstanceMeta,
    DicomSeriesRecord,
    InstanceDisplayMeta,
    WindowLevel,
    PixelUnitOption,
    PixelValueMeta,
)
from isotome_core.model.dicom_core import (
    DicomVolume,
    VolumeGeometry,
)
from isotome_core.volume_read_ahead import volume_read_ahead
from isotome_core.volume_storage import empty_voxel_grid as _allocate_volume

logger = logging.getLogger(__name__)


def fallback_volume_issue(series: DicomSeriesRecord) -> str:
    """Return a message key before allocating a volume, even for a sorted preview."""
    if series.modality.upper() in ("CT", "PT"):
        return ""
    return scalar_domain_issue(series.instances, mr=series.modality.upper() == "MR")


class VolumeBuildError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ReconstructionPlan:
    """Metadata-only grid and source order shared by navigation and pixel assembly."""
    geometry: VolumeGeometry
    instances: tuple[DicomInstanceMeta, ...]
    pet_grid: PetGridPlan | None


@dataclass(frozen=True, slots=True)
class _VolumeSources:
    instances: tuple[DicomInstanceMeta, ...]
    revisions: tuple[tuple[Path, FileRevision], ...]
    modality: str
    pet_start: str

    @classmethod
    def capture(cls, series, instances):
        # Fingerprinting has already checked every instance against its source.
        # Enhanced frames need only one check per physical file on each hit.
        unique = {i.path: i.source_revision for i in instances}
        revisions = tuple(unique.items()) if None not in unique.values() and isinstance(instances, tuple) else ()
        return cls(instances, revisions, series.modality, series.pet_series_start)

    def verify(self):
        for path, revision in self.revisions:
            check_render_cancelled()
            if file_revision(path) != revision:
                raise VolumeBuildError(_msg("results.changedSource"))


@dataclass(frozen=True, slots=True)
class _CompactCTPhase:
    """Internal backing only. Consumers always receive the original float32 domain."""
    stored: DicomVolume

    @classmethod
    def try_pack(cls, volume: DicomVolume, phase_count: int, budget: int) -> _CompactCTPhase | None:
        pixels = volume.modality_pixels
        # Only spend time packing when this can turn a cyclic stream of
        # evictions into a complete study plus one active float32 grid.
        if (pixels.dtype != np.float32 or not pixels.flags.c_contiguous
                or volume.suv_pixels is not None or volume.source_pixels is not None
                or not pixels.nbytes * (phase_count + 2) // 2 <= budget < pixels.nbytes * phase_count):
            return None
        try:
            packed = _allocate_volume(pixels.shape, np.int16, prefer_mapping=True)
            with np.errstate(invalid="ignore", over="ignore"):
                for a, b in cls._blocks(pixels, packed):
                    b[:] = a
                    # Includes signed zero. Fractional, padded and out-of-range
                    # samples retain the ordinary unmodified cache entry.
                    if not np.array_equal(a.view(np.uint32), b.astype(np.float32).view(np.uint32)):
                        return None
        except MemoryError:
            return None
        return cls(replace(volume, modality_pixels=packed))

    @staticmethod
    def _blocks(source, destination):
        a, b = source.reshape(-1), destination.reshape(-1)
        step = 1 << 18  # Check up to one MiB of float32 data at a time.
        for start in range(0, a.size, step):
            check_render_cancelled()
            yield a[start:start + step], b[start:start + step]

    def expand(self) -> DicomVolume:
        stored = self.stored.modality_pixels
        pixels = _allocate_volume(stored.shape, prefer_mapping=True)
        for a, b in self._blocks(stored, pixels):
            b[:] = a
        return replace(self.stored, modality_pixels=pixels)


class VolumeManager:
    def __init__(self, maximum_cache_bytes: int = 1024 * 1024 * 1024, *, compact_ct_phases: bool = False) -> None:
        self._maximum_cache_bytes = max(0, int(maximum_cache_bytes))
        self._compact_ct_phases = compact_ct_phases
        self._expanded: tuple[_CompactCTPhase, DicomVolume] | None = None
        self._volumes_by_series_uid: OrderedDict[
            tuple[str, int | None], DicomVolume | _CompactCTPhase
        ] = OrderedDict()
        self._sources: dict[tuple[str, int | None], _VolumeSources] = {}

    @property
    def cache_bytes(self):
        # SUV/modality often reference the same allocation. Count it once.
        buffers = {}
        for entry in self._volumes_by_series_uid.values():
            volume = entry.stored if isinstance(entry, _CompactCTPhase) else entry
            for array in (volume.modality_pixels, volume.source_pixels, volume.suv_pixels):
                if array is not None:
                    buffers[id(array)] = array.nbytes
        if self._expanded is not None:
            pixels = self._expanded[1].modality_pixels
            buffers[id(pixels)] = pixels.nbytes
        return sum(buffers.values())

    def clear_cache(self) -> None:
        """Release cached volumes on the render thread when leaving a workspace."""
        self._volumes_by_series_uid.clear()
        self._sources.clear()
        self._expanded = None

    def _trim_cache(self):
        # Retain one oversized volume: otherwise three MPR planes would decode
        # the same large series repeatedly. Live views own their references;
        # eviction only releases the worker cache's reference.
        while len(self._volumes_by_series_uid) > 1 and self.cache_bytes > self._maximum_cache_bytes:
            key, _ = self._volumes_by_series_uid.popitem(last=False)
            self._sources.pop(key, None)

    def get_volume(
        self,
        series_uid: str,
        phase_identifier: int | None = None,
    ) -> DicomVolume | None:
        key = (series_uid, phase_identifier)
        entry = self._volumes_by_series_uid.get(key)
        if entry is None:
            return None
        self._volumes_by_series_uid.move_to_end(key)
        if not isinstance(entry, _CompactCTPhase):
            self._expanded = None
            return entry
        if self._expanded is None or self._expanded[0] is not entry:
            self._expanded = (entry, entry.expand())
            self._trim_cache()
        return self._expanded[1]

    def get_or_build(
        self,
        series: DicomSeriesRecord,
        phase_identifier: int | None = None,
    ) -> DicomVolume:
        check_render_cancelled()
        if series.unreadable_instances:
            raise VolumeBuildError(_msg("import.incompleteSeries"))
        instances = series.instances
        if phase_identifier is not None:
            phase = series.phase_by_identifier(phase_identifier)
            if phase is None:
                raise VolumeBuildError(
                    "Unknown temporal phase: "
                    f"phase={phase_identifier}"
                )
            instances = phase.instances

        key = (series.series_instance_uid, phase_identifier)
        cached = self.get_volume(*key)
        source = self._sources.get(key)
        if source is not None and (source.modality != series.modality or source.pet_start != series.pet_series_start):
            cached = None
        # Repeated MPR and PET requests share the immutable scan tuple.
        # Recheck its files on every request, without serializing each pose
        # or hashing the same metadata again on each pan or slice change.
        if cached is not None and source is not None and source.instances is instances and source.revisions:
            source.verify()
            return cached

        fingerprint = series_fingerprint(replace(series, instances=instances), verify_sources=True)
        # The fingerprint describes the files *now*. An unversioned caller
        # may expect another patient at the same paths and SOP identifiers.
        # Only reuse a decode that also checked the same frame metadata.
        if (cached is not None and cached.fingerprint == fingerprint
                and source is not None and source.instances == instances):
            self._sources[key] = _VolumeSources.capture(series, instances)
            return cached

        logger.info("Building volume, phase=%s instances=%d", phase_identifier, len(instances))

        volume = self._build_volume(series, instances=instances)
        check_render_cancelled()
        volume.fingerprint = fingerprint
        packed = None
        if self._compact_ct_phases and phase_identifier is not None and series.modality == "CT":
            packed = _CompactCTPhase.try_pack(volume, series.phase_count, self._maximum_cache_bytes)
        if fingerprint != series_fingerprint(replace(series, instances=instances)):
            raise VolumeBuildError(_msg("results.changedSource"))
        self._expanded = (packed, volume) if packed is not None else None
        self._volumes_by_series_uid[key] = packed or volume
        self._volumes_by_series_uid.move_to_end(key)
        self._sources[key] = _VolumeSources.capture(series, instances)
        self._trim_cache()
        return volume

    # DICOM instances
    #     → 解码 PixelData
    #     → Slope / Intercept 转换为模态值
    #     → 根据空间位置排序
    #     → 校验矩阵、间距和方向
    #     → 逐帧填充 (slice, row, column) 数组
    #     → 建立体素坐标到患者物理坐标的映射
    #     → 提取 Axial / Coronal / Sagittal

    @staticmethod
    def _validate_instances(instances:tuple[DicomInstanceMeta,...]):
        if len(instances) < 2:
            raise VolumeBuildError(
                "MPR requires at least two DICOM instances"
            )

        first = instances[0]

        if first.rows is None or first.columns is None:
            raise VolumeBuildError(
                "DICOM Rows or Columns is missing"
            )

        if first.pixel_spacing is None:
            raise VolumeBuildError(
                "DICOM PixelSpacing is missing"
            )

        if first.image_orientation_patient is None:
            raise VolumeBuildError(
                "DICOM ImageOrientationPatient is missing"
            )


    @classmethod
    def validate_reconstruction_grid(
        cls, series: DicomSeriesRecord, *, allow_resampled_pet: bool = False,
    ) -> PetGridPlan | None:
        """Validate native source geometry by default, or plan a derived PET grid."""
        _, _, pet_grid = cls._slice_grid(series, allow_resampled_pet=allow_resampled_pet)
        return pet_grid

    @classmethod
    def _slice_grid(
        cls, series: DicomSeriesRecord, *, allow_resampled_pet: bool,
    ) -> tuple[np.ndarray, float, PetGridPlan | None]:
        from isotome_core.volume_view import regular_slice_grid
        if series.unreadable_instances:
            raise VolumeBuildError(_msg("import.incompleteSeries"))
        cls._validate_instances(series.instances)
        if any(i.image_facts for i in series.instances):
            raise VolumeBuildError(_msg("basic.twoDOnly"))
        if issue := fallback_volume_issue(series):
            raise VolumeBuildError(_msg(issue))
        if any(i.invalid_pet_mr_rescale for i in series.instances):
            raise VolumeBuildError(_msg("pixel.invalidRescale"))
        if any(i.samples_per_pixel > 1 or i.photometric_interpretation == "PALETTE COLOR"
               for i in series.instances):
            raise VolumeBuildError(_msg("viewer.colorVolumeUnsupported"))
        if len({item.frame_of_reference_uid for item in series.instances}) != 1:
            raise VolumeBuildError(_msg("text.0151"))
        first = series.instances[0]
        orientation = np.asarray(first.image_orientation_patient)
        if not np.isfinite([first.pixel_spacing.row, first.pixel_spacing.column]).all() or min(
                first.pixel_spacing.row, first.pixel_spacing.column) <= 0:
            raise VolumeBuildError("Invalid DICOM PixelSpacing")
        for item in series.instances:
            check_render_cancelled()
            # Avoid two NumPy comparisons per slice in the common case.
            # The grid check below still verifies all positions and directions.
            if (item.rows == first.rows and item.columns == first.columns
                    and item.pixel_spacing == first.pixel_spacing
                    and item.image_orientation_patient == first.image_orientation_patient
                    and item.image_position_patient is not None):
                continue
            cls._validate_instance_geometry(item, first.rows, first.columns,
                                           first.pixel_spacing.row, first.pixel_spacing.column, orientation)
        if allow_resampled_pet and series.modality.upper() == "PT":
            from isotome_core.pet import validate_pet_2d_series
            if any(i.patient_id_scope is None for i in series.instances):
                raise VolumeBuildError(_msg("import.invalidPatientAuthority"))
            # Resampled PET bypasses the regular grid validator.
            require_consistent_series(series.instances)
            validate_pet_2d_series(series)
            grid = plan_pet_grid(orientation, [item.image_position_patient for item in series.instances])
            return grid.order, grid.slice_spacing, grid
        order, spacing = regular_slice_grid(series)
        return order, spacing, None

    @classmethod
    def plan_reconstruction(cls, series: DicomSeriesRecord) -> ReconstructionPlan:
        """Validate and describe one source grid without allocating or decoding pixels."""
        instances = series.instances
        if any(i.image_facts for i in instances):
            raise VolumeBuildError(_msg("basic.twoDOnly"))
        from isotome_core.mr import validate_mr_series
        validate_mr_series(series, volume=True)
        from isotome_core.ct import ct_series_error
        if error := ct_series_error(series, volume=True):
            raise VolumeBuildError(error)
        order, slice_spacing, pet_grid = cls._slice_grid(series, allow_resampled_pet=True)
        first = instances[0]

        orientation = np.asarray(
            first.image_orientation_patient,
            dtype=np.float64,
        )

        # DICOM IOP 前三项是列索引增加方向，后三项是行索引增加方向。
        column_index_direction = cls._normalize(orientation[:3])
        row_index_direction = cls._normalize(orientation[3:])

        slice_index_direction = cls._normalize(
            np.cross(column_index_direction, row_index_direction)
        )

        ordered = tuple(instances[index] for index in order)
        geometry = VolumeGeometry(
            slice_count=len(ordered),
            rows=first.rows,
            columns=first.columns,
            row_spacing=first.pixel_spacing.row,
            column_spacing=first.pixel_spacing.column,
            slice_spacing=slice_spacing,
            origin_patient=ordered[0].image_position_patient,
            slice_index_direction_patient=cls._to_vector3(slice_index_direction),
            row_index_direction_patient=cls._to_vector3(row_index_direction),
            column_index_direction_patient=cls._to_vector3(column_index_direction),
        )
        return ReconstructionPlan(geometry, ordered, pet_grid)

    def _build_volume(
        self,
        series: DicomSeriesRecord,
        *,
        instances: tuple[DicomInstanceMeta, ...] | None = None,
    ) -> DicomVolume:
        instances = series.instances if instances is None else instances
        plan = self.plan_reconstruction(replace(series, instances=instances))
        ordered, pet_grid = plan.instances, plan.pet_grid
        frames = _read_volume_frames(ordered, series.modality.upper(), series.pet_series_start)
        volume_pixels = frames.pixels
        source_pixels = frames.source_pixels
        if pet_grid is not None and pet_grid.requires_resampling:
            # SUV conversion may vary by frame. Interpolate each calibrated domain,
            # preserving the shared buffer when SUV is unavailable for the series.
            volume_pixels = resample_pet_planes(frames.pixels, pet_grid)
            if frames.source_pixels is frames.pixels:
                source_pixels = volume_pixels
            elif frames.source_pixels is not None:
                source_pixels = resample_pet_planes(frames.source_pixels, pet_grid)
        geometry = plan.geometry
        if volume_pixels.shape != (geometry.slice_count, geometry.rows, geometry.columns):
            raise VolumeBuildError(_msg("results.geometryMismatch"))

        volume = DicomVolume(
            modality_pixels=volume_pixels,
            geometry=geometry,
            series_uid=series.series_instance_uid,
            default_window=frames.window,
            representative_instance_meta=frames.representative_meta,
            suv_pixels=volume_pixels if frames.value_meta.is_suv else None,
            suv_value_meta=frames.value_meta if frames.value_meta.is_suv else None,
            pixel_value_meta=frames.value_meta,
            source_pixels=source_pixels,
            source_value_meta=frames.source_meta,
            value_unit_windows=frames.unit_windows,
        )
        volume.mr_windows = frames.mr_windows
        return volume

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        length = float(np.linalg.norm(vector))

        if length <= 1e-8:
            raise VolumeBuildError(
                "Invalid zero-length direction vector"
            )

        return vector / length

    @staticmethod
    def _to_vector3(
            vector: np.ndarray,
    ) -> tuple[float, float, float]:
        if vector.shape != (3,):
            raise ValueError(
                f"Expected a 3D vector, got shape={vector.shape}"
            )

        return (
            float(vector[0]),
            float(vector[1]),
            float(vector[2]),
        )

    @staticmethod
    def _validate_instance_geometry(
        instance: DicomInstanceMeta,
        rows: int,
        columns: int,
        row_spacing: float,
        column_spacing: float,
        orientation: np.ndarray,
    ) -> None:
        if instance.rows != rows or instance.columns != columns:
            raise VolumeBuildError(
                f"Inconsistent Rows/Columns: path={instance.path}"
            )

        if instance.pixel_spacing is None:
            raise VolumeBuildError(
                f"Missing PixelSpacing: path={instance.path}"
            )

        if not np.allclose(
            [
                instance.pixel_spacing.row,
                instance.pixel_spacing.column,
            ],
            [row_spacing, column_spacing],
            rtol=1e-4,
            atol=1e-5,
        ):
            raise VolumeBuildError(
                f"Inconsistent PixelSpacing: path={instance.path}"
            )

        if instance.image_orientation_patient is None:
            raise VolumeBuildError(
                f"Missing ImageOrientationPatient: "
                f"path={instance.path}"
            )

        if not np.allclose(
            instance.image_orientation_patient,
            orientation,
            rtol=1e-4,
            atol=1e-5,
        ):
            raise VolumeBuildError(
                f"Inconsistent ImageOrientationPatient: "
                f"path={instance.path}"
            )

        if instance.image_position_patient is None:
            raise VolumeBuildError(
                f"Missing ImagePositionPatient: "
                f"path={instance.path}"
            )


@dataclass(frozen=True)
class _VolumeFrames:
    pixels: np.ndarray
    source_pixels: np.ndarray | None
    value_meta: PixelValueMeta
    source_meta: PixelValueMeta | None
    window: WindowLevel
    representative_meta: InstanceDisplayMeta
    unit_windows: dict[str, WindowLevel] | None = None
    mr_windows: tuple[WindowLevel, WindowLevel] | None = None


def _series_pet_rwvm_options(value_metas: list[PixelValueMeta]) -> tuple[PixelUnitOption, ...]:
    """Use only maps which can be applied to the completed source volume."""
    common = {option.unit_id: option for option in value_metas[0].unit_options if option.available}
    for meta in value_metas[1:]:
        available = {option.unit_id: option for option in meta.unit_options if option.available}
        for unit_id, first in tuple(common.items()):
            current = available.get(unit_id)
            if (current is None
                    or not isclose(current.scale_from_source, first.scale_from_source, rel_tol=1e-10)
                    or not isclose(current.offset_from_source, first.offset_from_source, rel_tol=1e-10, abs_tol=1e-12)):
                del common[unit_id]
    return tuple(common.values())


def _read_volume_frames(instances: tuple[DicomInstanceMeta, ...], modality: str, pet_series_start: str) -> _VolumeFrames:
    """Decode validated, spatially ordered frames without retaining duplicate volumes."""
    first = instances[0]
    shape = (len(instances), first.rows, first.columns)
    # Fill one destination per quantitative domain. Never retain a list of
    # decoded slices and then allocate another complete volume with np.stack.
    volume_pixels = _allocate_volume(shape)
    source_pixels = None
    value_metas: list[PixelValueMeta] = []
    source_meta = None
    # Sequential loading revisits no frames; retain only the current decode.
    loader = DicomLoader(maximum_cache_frames=1)
    default_window: WindowLevel | None = None
    source_window: WindowLevel | None = None
    source_header = None
    window_distance = len(instances)
    pet_windows: list[WindowLevel] = []
    pet_source_windows: list[WindowLevel] = []
    pet_rwvm_windows: dict[str, list[WindowLevel]] = {}
    nonempty_pet_metas: list[PixelValueMeta] = []
    unit_windows = None
    representative_meta: InstanceDisplayMeta | None = None
    lossy_history = False

    fallback_domain = None
    hint = volume_read_ahead(instances, modality)
    for index, instance in enumerate(instances):
        check_render_cancelled()
        if hint is not None and not hint(index):
            hint = None
        dataset, modality_pixels = loader.read_frame(instance.path, instance.frame_index,
                                                     expected_instance=instance)
        lossy_history = lossy_history or has_lossy_history(dataset)

        if invalid_scalar_rescale(dataset):
            raise VolumeBuildError(_msg("pixel.invalidRescale"))
        if modality_pixels.ndim != 2:
            raise VolumeBuildError(
                f"Only single-frame 2D instances are currently "
                f"supported: path={instance.path}"
            )

        if modality_pixels.shape != (first.rows, first.columns):
            raise VolumeBuildError(
                f"Inconsistent pixel matrix: path={instance.path} "
                f"shape={modality_pixels.shape}"
            )

        display_pixels, value_meta, value_scale = loader.to_display_values(
            dataset, modality_pixels, pet_series_start=pet_series_start,
        )
        if modality == "CT" and ct_volume_domain(dataset) != volume_domain(instance):
            raise VolumeBuildError(_msg("ct.unsupportedUnits"))
        if modality not in ("CT", "PT"):
            # Units (e.g. NM counts) may be present without RescaleType.
            # Missing evidence cannot stand in for a declared physical unit.
            domain = fallback_calibration(dataset)
            if fallback_domain is not None and domain != fallback_domain:
                raise VolumeBuildError(_msg("mr.mixedUnits" if modality == "MR" else "pixel.mixedUnits"))
            fallback_domain = domain
        value_metas.append(value_meta)
        if index == 0:
            if modality == "PT" and value_meta.source_unit == "BQML":
                source_pixels = _allocate_volume(shape)
            if modality == "PT":
                _, source_meta, _ = loader.to_display_values(
                    dataset, modality_pixels, preferred_unit="source", pet_series_start=pet_series_start,
                )
        if default_window is None:
            default_window = loader.resolve_window(
                dataset=dataset,
                target_window=None,
                modality_pixels=display_pixels,
                pixel_value_meta=value_meta,
                value_scale=value_scale,
            )
            representative_meta = loader.extract_instance_meta(
                dataset
            )

        if modality in ("CT", "MR"):
            # An edge slice may contain mostly background and have a very
            # narrow, valid VOI. Use one actual source pair nearest the physical
            # midpoint of this regular grid. On a tie, prefer the upper index
            # (the default 2D slice for an even-sized stack).
            distance = abs(2 * index - (len(instances) - 1))
            if distance <= window_distance:
                window, _ = source_voi(dataset)
                if window is not None:
                    source_window, source_header = window, dataset
                    window_distance = distance

        if modality == "PT":
            pet_windows.append(loader.resolve_window(dataset, None, display_pixels,
                                                      value_meta, value_scale))
            if source_meta is not None:
                pet_source_windows.append(loader.resolve_window(dataset, None, modality_pixels,
                                                                 source_meta, 1.0))
            if np.isfinite(modality_pixels).any():
                nonempty_pet_metas.append(value_meta)
                for option in value_meta.unit_options:
                    if not option.available:
                        continue
                    if option.unit_id == value_meta.unit_id:
                        window = pet_windows[-1]
                    elif option.unit_id == "source":
                        window = pet_source_windows[-1]
                    elif not value_meta.has_pet_rwvm:
                        upper = max(.001, pet_source_windows[-1].width * option.scale_from_source)
                        window = WindowLevel(upper / 2, upper)
                    else:
                        meta = loader.pet_rwvm_value_meta(value_meta.source_unit, option, value_meta.unit_options)
                        window = loader.resolve_window(dataset, None, option.convert_source(modality_pixels),
                                                       meta, option.scale_from_source)
                    pet_rwvm_windows.setdefault(option.unit_id, []).append(window)

        volume_pixels[index] = modality_pixels if modality == "PT" and source_pixels is None else display_pixels
        if source_pixels is not None:
            source_pixels[index] = modality_pixels

    value_meta = value_metas[0]
    if modality == "MR" and len({m.unit for m in value_metas}) != 1:
        raise VolumeBuildError(_msg("mr.mixedUnits"))
    if modality == "PT":
        if len({m.source_unit for m in value_metas}) != 1:
            raise VolumeBuildError(_msg('text.0152'))
        if any(meta.has_pet_rwvm for meta in nonempty_pet_metas):
            options = _series_pet_rwvm_options(nonempty_pet_metas)
            available = {option.unit_id: option for option in options}
            native_id = source_meta.unit_id
            native = available.get(native_id)
            if native is None:
                raise VolumeBuildError(_msg('text.0154'))
            if value_meta.source_unit == "GML":
                option = native
            else:
                option = available.get("suvbw") or (available.get("kbqml") if value_meta.source_unit != "BQML" else None) or native
            source_pixels = volume_pixels if source_pixels is None else source_pixels
            source_meta = replace(source_meta, unit_options=options)
            if any(option.unit_id not in available for meta in nonempty_pet_metas
                   for option in meta.unit_options if option.available):
                source_meta = replace(source_meta, warning=_msg("pet.calibrationDiffers"))
            unit_windows = {unit_id: max(pet_rwvm_windows[unit_id], key=lambda w: w.width) for unit_id in available}
            value_meta = (source_meta if option is native else
                          loader.pet_rwvm_value_meta(value_meta.source_unit, option, options))
            volume_pixels = option.convert_source(source_pixels)
            pet_windows = pet_rwvm_windows[option.unit_id]
        elif value_meta.source_unit == "BQML":
            warning = next((m.warning for m in value_metas if m.quantification == "unavailable"), None)
            if warning:
                options = tuple(replace(o, available=False, warning=warning)
                                if o.unit_id == "suvbw" else o
                                for o in source_meta.unit_options)
                source_meta = replace(source_meta, unit="Bq/ml", unit_id="source",
                                      scale_from_source=1.0, suv_type=None,
                                      quantification="unavailable", warning=warning,
                                      unit_options=options)
                value_meta = source_meta
                # A missing factor in any slice invalidates SUV for the whole
                # series. Share the completed source buffer, never mixed domains.
                volume_pixels = source_pixels
                pet_windows = pet_source_windows
            elif not np.allclose([m.scale_from_source for m in value_metas], value_meta.scale_from_source,
                                 rtol=1e-6, atol=0):
                warning = _msg('text.0153')
                value_meta = replace(value_meta, warning=warning)
                source_meta = replace(source_meta, warning=warning)
        elif len({(m.unit, m.suv_type) for m in value_metas}) != 1:
            raise VolumeBuildError(_msg('text.0154'))
        # A first slice with little uptake may carry a very narrow DICOM
        # window. Choose a single range covering the per-slice presets in
        # the final quantitative domain, then keep it fixed while browsing.
        upper = max(window.center + window.width / 2 for window in pet_windows)
        default_window = WindowLevel(upper / 2, upper)

    # 体数据轴顺序：(slice, row, column)
    check_render_cancelled()

    mr_windows = None
    if source_window is not None:
        # Keep the window, its function and its precision together. Extract
        # display metadata only for the selected header, not for each candidate.
        default_window = source_window
        representative_meta = loader.extract_instance_meta(source_header)
    elif modality == "MR":
        from isotome_core.mr import mr_volume_windows
        mr_windows = mr_volume_windows(volume_pixels)
        default_window = mr_windows[0]
    elif modality == "CT" and value_meta.unit != "HU":
        from isotome_core.mr import automatic_mr_window
        default_window = automatic_mr_window(volume_pixels)
    if default_window is None or representative_meta is None:
        raise VolumeBuildError("Could not determine the volume display metadata")
    if lossy_history and not representative_meta.lossy_history:
        representative_meta = replace(representative_meta, lossy_history=True)
    return _VolumeFrames(volume_pixels, source_pixels, value_meta, source_meta,
                         default_window, representative_meta, unit_windows, mr_windows)


def series_fingerprint(series: DicomSeriesRecord, *, verify_sources=False) -> str:
    entries = []
    source_stats = {}
    for item in series.instances:
        check_render_cancelled()
        # Enhanced frames share a file. Stat it once within this fingerprint,
        # but read it again on the next call to detect replaced source files.
        if item.path not in source_stats:
            source_stats[item.path] = file_revision(item.path)
        if verify_sources:
            try:
                check_source_revision(item, source_stats[item.path])
            except ValueError as exc:
                raise VolumeBuildError(_msg("results.changedSource")) from exc
        entries.append((item.sop_instance_uid, item.frame_index, item.image_position_patient,
                        item.image_orientation_patient, item.rows, item.columns,
                        item.pixel_spacing, item.frame_of_reference_uid,
                        source_stats[item.path]))
    return sha256(repr(entries).encode()).hexdigest()
