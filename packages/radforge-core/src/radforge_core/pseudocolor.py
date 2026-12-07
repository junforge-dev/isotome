from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import numpy as np


DEFAULT_PSEUDOCOLOR_PRESET = "bw"
PSEUDOCOLOR_REGISTRY_VERSION = "dicomvision-2026.2"


@dataclass(frozen=True)
class PseudocolorDefinition:
    key: str
    label: str
    version: str
    provenance: str
    license: str
    lut: np.ndarray

    @property
    def sha256(self) -> str:
        return sha256(np.ascontiguousarray(self.lut, dtype=np.uint8).tobytes()).hexdigest()


ColorStop = tuple[float, tuple[int, int, int]]


COLOR_MAP_SPECS: dict[str, tuple[str, tuple[ColorStop, ...]]] = {
    "grayscale": (
        "BW",
        ((0.0, (0, 0, 0)), (1.0, (255, 255, 255))),
    ),
    "grayscale-inverted": (
        "BW Inverse",
        ((0.0, (255, 255, 255)), (1.0, (0, 0, 0))),
    ),
    "blackbody": (
        "Black Body",
        (
            (0.0, (0, 0, 0)),
            (0.28, (105, 0, 0)),
            (0.52, (238, 45, 0)),
            (0.72, (255, 205, 0)),
            (1.0, (255, 255, 255)),
        ),
    ),
    "cardiac": (
        "Cardiac",
        (
            (0.0, (0, 255, 48)),
            (0.20, (0, 190, 255)),
            (0.42, (25, 0, 255)),
            (0.64, (255, 0, 160)),
            (0.82, (255, 65, 0)),
            (1.0, (255, 255, 0)),
        ),
    ),
    "flow": (
        "Flow",
        (
            (0.0, (0, 70, 108)),
            (0.28, (0, 120, 235)),
            (0.52, (0, 0, 0)),
            (0.76, (206, 42, 0)),
            (1.0, (255, 245, 205)),
        ),
    ),
    "french": (
        "French",
        (
            (0.0, (10, 20, 45)),
            (0.22, (0, 110, 92)),
            (0.45, (18, 170, 60)),
            (0.66, (225, 194, 5)),
            (0.84, (205, 35, 102)),
            (1.0, (130, 50, 188)),
        ),
    ),
    "gray-rainbow": (
        "Gray Rainbow",
        (
            (0.0, (0, 0, 0)),
            (0.18, (34, 25, 88)),
            (0.34, (35, 115, 132)),
            (0.55, (115, 148, 134)),
            (0.76, (205, 185, 164)),
            (1.0, (255, 255, 255)),
        ),
    ),
    "hot-green": (
        "Hot Green",
        (
            (0.0, (0, 0, 0)),
            (0.32, (0, 54, 8)),
            (0.66, (20, 185, 45)),
            (1.0, (245, 255, 235)),
        ),
    ),
    "hot-iron": (
        "Hot Iron",
        (
            (0.0, (0, 0, 0)),
            (0.35, (125, 0, 0)),
            (0.68, (255, 82, 0)),
            (0.86, (255, 225, 0)),
            (1.0, (255, 255, 255)),
        ),
    ),
    "rainbow": (
        "Rainbow",
        (
            (0.0, (0, 0, 60)),
            (0.20, (0, 80, 255)),
            (0.40, (0, 230, 210)),
            (0.60, (60, 220, 0)),
            (0.80, (255, 225, 0)),
            (1.0, (255, 0, 0)),
        ),
    ),
}


def _hex(color: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


# Preserve the persisted settings palette IDs alongside the viewport palettes.
COLOR_MAP_SPECS['bwInverse'] = ('BW Inverse · Classic', ((0.0, (255, 255, 255)), (1.0, (0, 0, 0))))
COLOR_MAP_SPECS['blackBody'] = ('Black Body · Classic', ((0.0, (0, 0, 0)), (0.25, (160, 0, 0)), (0.5, (255, 66, 0)), (0.75, (255, 229, 0)), (1.0, (255, 255, 255))))
COLOR_MAP_SPECS['hotIron'] = ('Hot Iron · Classic', ((0.0, (0, 0, 0)), (0.25, (128, 0, 0)), (0.5, (255, 35, 0)), (0.75, (255, 173, 64)), (1.0, (255, 255, 255))))
COLOR_MAP_SPECS['hotMetal'] = ('Hot Metal', ((0.0, (0, 0, 0)), (0.25, (121, 0, 0)), (0.5, (194, 42, 0)), (0.75, (232, 190, 32)), (1.0, (255, 255, 223))))
COLOR_MAP_SPECS['pet'] = ('PET', ((0.0, (0, 0, 0)), (0.25, (0, 123, 123)), (0.5, (89, 0, 200)), (0.75, (231, 126, 33)), (1.0, (255, 255, 255))))

def color_map_options() -> list[dict]:
    return [
        {
            "colorMap": color_map,
            "label": label,
            "stops": [
                {"position": position, "color": _hex(color)}
                for position, color in stops
            ],
        }
        for color_map, (label, stops) in COLOR_MAP_SPECS.items()
    ]


@lru_cache(maxsize=None)
def color_lut(color_map: str) -> np.ndarray:
    try:
        _, stops = COLOR_MAP_SPECS[color_map]
    except KeyError as error:
        raise ValueError(f"Unknown color map: {color_map}") from error

    sample = np.arange(256, dtype=np.float64)
    stop_positions = np.array(
        [position * 255.0 for position, _ in stops],
        dtype=np.float64,
    )
    channels = [
        np.interp(
            sample,
            stop_positions,
            np.array([color[channel] for _, color in stops]),
        )
        for channel in range(3)
    ]
    return np.ascontiguousarray(
        np.rint(np.stack(channels, axis=-1)),
        dtype=np.uint8,
    )


def apply_color_map(pixels: np.ndarray, color_map: str) -> np.ndarray:
    grayscale = np.ascontiguousarray(pixels, dtype=np.uint8)
    if grayscale.ndim != 2:
        raise ValueError("Pseudo-color input must be a two-dimensional image")
    if color_map == "grayscale":
        return grayscale
    if color_map == "grayscale-inverted":
        return np.ascontiguousarray(255 - grayscale, dtype=np.uint8)
    return np.ascontiguousarray(color_lut(color_map)[grayscale])


def _channel(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0.0, 255.0).astype(np.uint8)


def _linear_gray(*, inverse: bool = False) -> np.ndarray:
    values = np.arange(256, dtype=np.float64)
    if inverse:
        values = 255.0 - values
    channel = _channel(values)
    return np.stack((channel, channel, channel), axis=-1)


def _normalized_axis() -> np.ndarray:
    return np.arange(256, dtype=np.float64) / 255.0


def _hot_iron() -> np.ndarray:
    """Continuous black/red/orange/white ramp generated at all 256 entries."""
    x = _normalized_axis()
    return _channel(
        np.stack(
            (
                np.clip(2.0 * x, 0.0, 1.0),
                np.clip(2.0 * x - 1.0, 0.0, 1.0),
                np.clip(4.0 * x - 3.0, 0.0, 1.0),
            ),
            axis=-1,
        )
        * 255.0
    )


def _hot_metal() -> np.ndarray:
    """Metal-style hot ramp with longer red and yellow transition regions."""
    x = _normalized_axis()
    return _channel(
        np.stack(
            (
                np.clip(1.4 * x, 0.0, 1.0),
                np.clip(2.8 * x - 1.4, 0.0, 1.0),
                np.clip(4.0 * x - 3.0, 0.0, 1.0),
            ),
            axis=-1,
        )
        * 255.0
    )


def _black_body() -> np.ndarray:
    x = _normalized_axis()
    return _channel(
        np.stack(
            (
                np.clip(3.0 * x, 0.0, 1.0),
                np.clip(3.0 * x - 1.0, 0.0, 1.0),
                np.clip(3.0 * x - 2.0, 0.0, 1.0),
            ),
            axis=-1,
        )
        * 255.0
    )


def _hsv_ramp(
    *,
    hue_start: float,
    hue_end: float,
    saturation_start: float = 1.0,
    saturation_end: float = 0.0,
    value_start: float = 0.20,
    value_end: float = 1.0,
) -> np.ndarray:
    count = 256
    hue = np.linspace(hue_start, hue_end, count, dtype=np.float64)
    saturation = np.linspace(saturation_start, saturation_end, count, dtype=np.float64)
    value = np.linspace(value_start, value_end, count, dtype=np.float64)
    chroma = value * saturation
    hue_sector = (hue % 1.0) * 6.0
    x = chroma * (1.0 - np.abs(hue_sector % 2.0 - 1.0))
    zeros = np.zeros_like(chroma)
    rgb_prime = np.empty((count, 3), dtype=np.float64)
    sectors = np.floor(hue_sector).astype(np.int32) % 6
    candidates = (
        (chroma, x, zeros),
        (x, chroma, zeros),
        (zeros, chroma, x),
        (zeros, x, chroma),
        (x, zeros, chroma),
        (chroma, zeros, x),
    )
    for sector, candidate in enumerate(candidates):
        mask = sectors == sector
        rgb_prime[mask] = np.stack(candidate, axis=-1)[mask]
    rgb = rgb_prime + (value - chroma)[:, None]
    return _channel(rgb * 255.0)


def _pet_ramp() -> np.ndarray:
    x = _normalized_axis()
    red = np.where(x < 0.25, 0.0, np.where(x < 0.75, 2.0 * x - 0.5, 1.0))
    green = np.where(x < 0.25, 2.0 * x, np.where(x < 0.5, 1.0 - 2.0 * x, 2.0 * x - 1.0))
    blue = np.where(x < 0.5, 2.0 * x, np.where(x < 0.75, 3.0 - 4.0 * x, 4.0 * x - 3.0))
    return _channel(np.stack((red, green, blue), axis=-1) * 255.0)


def _rainbow() -> np.ndarray:
    return _hsv_ramp(
        hue_start=0.75,
        hue_end=0.0,
        saturation_start=1.0,
        saturation_end=0.82,
        value_start=0.40,
        value_end=1.0,
    )


def _definition(key: str, label: str, lut: np.ndarray) -> PseudocolorDefinition:
    frozen = np.ascontiguousarray(lut, dtype=np.uint8)
    frozen.setflags(write=False)
    return PseudocolorDefinition(
        key=key,
        label=label,
        version=PSEUDOCOLOR_REGISTRY_VERSION,
        provenance="RadForge analytic 256-entry palette",
        license="Apache-2.0",
        lut=frozen,
    )


_DEFINITIONS: dict[str, PseudocolorDefinition] = {
    "bw": _definition("bw", "BW", _linear_gray()),
    "bwinverse": _definition("bwinverse", "BWInverse", _linear_gray(inverse=True)),
    "blackbody": _definition("blackbody", "BlackBody", _black_body()),
    "hotiron": _definition("hotiron", "HotIron", _hot_iron()),
    "hotmetal": _definition("hotmetal", "HotMetal", _hot_metal()),
    "pet": _definition("pet", "PET", _pet_ramp()),
    "rainbow": _definition("rainbow", "Rainbow", _rainbow()),
}

_ALIASES = {
    "petct-rainbow": "hotmetal",
}


def normalize_pseudocolor_preset(value: str | None) -> str:
    normalized = str(value or "").strip().lower().removeprefix("pseudocolor:")
    normalized = _ALIASES.get(normalized, normalized)
    return normalized if normalized in _DEFINITIONS else DEFAULT_PSEUDOCOLOR_PRESET


def pseudocolor_definition(preset: str | None) -> PseudocolorDefinition:
    return _DEFINITIONS[normalize_pseudocolor_preset(preset)]


def apply_pseudocolor(grayscale_pixels: np.ndarray, preset: str | None) -> np.ndarray:
    return build_lut(normalize_pseudocolor_preset(preset))[
        np.asarray(grayscale_pixels, dtype=np.uint8)
    ]


def pseudocolor_background_color(preset: str | None) -> tuple[int, int, int]:
    """Return the active LUT colour for pixels outside the acquired FOV."""
    return tuple(int(component) for component in build_lut(normalize_pseudocolor_preset(preset))[0])


@lru_cache(maxsize=None)
def build_lut(preset: str) -> np.ndarray:
    return pseudocolor_definition(preset).lut
