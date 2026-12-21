from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isotome_core.image_facts import ImageFacts

import numpy as np
from isotome_core.model.display_mapping import SourcePalette

@dataclass(frozen=True, slots=True)
class WindowLevel:
    center: float
    width: float


@dataclass(frozen=True, slots=True)
class PixelUnitOption:
    """One truthful display/measurement unit derived from source pixels."""

    unit_id: str
    label: str
    unit: str
    scale_from_source: float
    available: bool = True
    warning: str | None = None
    offset_from_source: float = 0.0

    def convert_source(self, values):
        if self.scale_from_source == 1 and self.offset_from_source == 0:
            return values
        scaled = values * self.scale_from_source
        return scaled + self.offset_from_source if self.offset_from_source else scaled


@dataclass(frozen=True, slots=True)
class PixelValueMeta:
    """Describe the real-world values exposed by one rendered frame."""

    unit: str = ""
    suv_type: str | None = None
    source_unit: str | None = None
    quantification: str = "native"
    warning: str | None = None
    unit_id: str = "native"
    scale_from_source: float = 1.0
    unit_options: tuple[PixelUnitOption, ...] = ()
    offset_from_source: float = 0.0
    has_pet_rwvm: bool = False
    ct_unit_basis: str = ""

    @property
    def is_suv(self) -> bool:
        return self.unit.casefold().startswith("suv")


@dataclass(frozen=True, slots=True)
class PixelSpacing:
    row: float
    column: float


@dataclass(frozen=True, slots=True)
class ImageGeometryMeta:
    rows: int
    columns: int
    pixel_spacing: PixelSpacing
    image_position_patient: tuple[float, float, float] | None
    image_orientation_patient: (
        tuple[float, float, float, float, float, float]
        | None
    )


@dataclass(frozen=True, slots=True)
class MrParameters:
    repetition_time: float | None = None
    echo_time: float | None = None
    inversion_time: float | None = None
    flip_angle: float | None = None
    field_strength: float | None = None
    echo_number: float | None = None
    b_value: float | None = None
    diffusion_direction: tuple[str, ...] = ()
    temporal_position: float | None = None
    image_type: tuple[str, ...] = ()
    component: str = ""
    stack_id: str = ""


@dataclass(frozen=True, slots=True)
class VoiLut:
    """DICOM modality-domain lookup, normalized to display gray levels."""

    first: int
    values: bytes = field(repr=False)

    def apply(self, pixels: np.ndarray, inverted: bool = False) -> np.ndarray:
        valid = np.isfinite(pixels)
        gray = np.zeros(pixels.shape, dtype=np.uint8)
        values = np.frombuffer(self.values, dtype=np.uint8)
        indices = np.clip(pixels[valid].astype(np.float64) - self.first, 0, values.size - 1)
        mapped = values[indices.astype(np.intp)]
        gray[valid] = 255 - mapped if inverted else mapped
        return gray


@dataclass(frozen=True, slots=True)
class InstanceDisplayMeta:
    instance_number: int | None
    sop_instance_uid: str | None
    manufacturer: str | None
    kvp: float | None
    tube_current_ma: float | None
    slice_thickness: float | None
    rows: int | None
    columns: int | None
    pixel_spacing: tuple[float, float] | None
    image_position: tuple[float, float, float] | None
    slice_location: float | None
    radiopharmaceutical: str | None = None
    pet_units: str | None = None
    suv_type: str | None = None
    decay_correction: str | None = None
    corrected_image: tuple[str, ...] = ()
    mr_parameters: MrParameters | None = None
    photometric_interpretation: str = ""
    frame_index: int | None = None
    voi_lut_function: str = "LINEAR_EXACT"
    continuous_width_limit: float | None = None
    voi_lut: VoiLut | None = None
    # A positive (0028,2110) declaration on a contributing source object.
    # False does not prove the pixels have always been lossless.
    lossy_history: bool = False

    def grayscale_inverted(self, manual: bool = False) -> bool:
        """Combine source grayscale polarity and the user's display inversion once."""
        return manual ^ (self.photometric_interpretation.strip().upper() == "MONOCHROME1")

    def minimum_window_width(self, default: float) -> float:
        if self.voi_lut_function == "LINEAR":
            return max(default, 1.0)
        return min(default, self.continuous_width_limit or default)


@dataclass(frozen=True, slots=True)
class FrameDisplayMeta:
    slice_index: int
    slice_count: int
    window: WindowLevel
    inverted: bool
    instance_meta: InstanceDisplayMeta
    geometry: ImageGeometryMeta
    pixel_value_meta: PixelValueMeta = PixelValueMeta()
    window_pixels: np.ndarray | None = field(default=None, compare=False, repr=False)
    supplemental_overlay: np.ndarray | None = field(default=None, compare=False, repr=False)
    source_palette: SourcePalette | None = field(default=None, compare=False, repr=False)
    automatic_window: WindowLevel | None = None

    stack_phase: tuple[tuple[str, int | float | str], ...] | None = ()
    frame_of_reference_uid: str = ""
    image_facts: ImageFacts | None = None
    source_window: WindowLevel | None = None


@dataclass(frozen=True, slots=True)
class PointerDisplayMeta:
    pointer_x: float | None
    pointer_y: float | None
    pointer_value: float | None


@dataclass(frozen=True, slots=True)
class DicomLoadResult:
    window: WindowLevel
    inverted: bool
    image: np.ndarray | None
    modality_pixel: np.ndarray | None
    instance_meta: InstanceDisplayMeta
    pixel_value_meta: PixelValueMeta = PixelValueMeta()
    window_pixels: np.ndarray | None = field(default=None, compare=False, repr=False)
    supplemental_overlay: np.ndarray | None = field(default=None, compare=False, repr=False)
    source_palette: SourcePalette | None = field(default=None, compare=False, repr=False)
    # PET units can vary per request. Retain the unconverted plane without a copy.
    source_pixels: np.ndarray | None = field(default=None, compare=False, repr=False)
    # A presentation file may have been opened at a manually supplied window.
    source_window: WindowLevel | None = None
