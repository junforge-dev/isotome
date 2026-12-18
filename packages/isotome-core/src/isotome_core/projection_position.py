"""Source angles for classic XA (patient) and XRF (equipment), PS3.3 C.8.7.5–6."""
from dataclasses import dataclass, field
from math import isfinite


def _finite(value, limit):
    try:
        number = float(value)
        if isfinite(number) and abs(number) <= limit:
            return number
    except (ValueError, TypeError, OverflowError):
        pass
    return None


@dataclass(frozen=True, slots=True)
class _Axis:
    first: float | None
    limit: float
    static: bool
    offsets: tuple[float, ...] = field(default=(), repr=False, hash=False)

    def at(self, index):
        if self.first is None:
            return None
        if self.offsets:
            # One value is an average per-frame change. Multiple values are
            # offsets from the base angle, not successive increments.
            delta = self.offsets[0] * index if len(self.offsets) == 1 else self.offsets[index]
            return _finite(self.first + delta, self.limit)
        return self.first if self.static or index == 0 else None


def _axis(ds, name, motion, count, limit):
    key = "Positioner" + name + "Angle"
    first = _finite(ds.get(key), limit)
    values = ds.get(key + "Increment")
    static = motion == "STATIC" and values is None
    if first is not None and values is not None and count > 1:
        if not hasattr(values, "__len__") or isinstance(values, str):
            values = (values,)
        if not isinstance(values, bytes) and len(values) in (1, count):
            offsets = tuple(_finite(v, 2 * limit) for v in values)
            if None not in offsets and (motion == "DYNAMIC" or motion == "STATIC" and not any(offsets)):
                return _Axis(first, limit, False, offsets)
    return _Axis(first, limit, static)


@dataclass(frozen=True, slots=True)
class Positioner:
    count: int
    primary: _Axis | None = None
    secondary: _Axis | None = None
    column: float | None = None

    def at(self, index):
        if not 0 <= index < self.count:
            return None, None, None
        return (self.primary.at(index) if self.primary else None,
                self.secondary.at(index) if self.secondary else None, self.column)

    def estimated(self, index):
        return 0 < index < self.count and any(axis and len(axis.offsets) == 1 and axis.offsets[0] != 0
                                               and axis.at(index) is not None for axis in (self.primary, self.secondary))


def positioner(ds, kind, count):
    if kind == "RF":
        return Positioner(count, column=_finite(ds.get("ColumnAngulation"), 90))
    motion = str(ds.get("PositionerMotion", "")).strip().upper()
    return Positioner(count, _axis(ds, "Primary", motion, count, 180), _axis(ds, "Secondary", motion, count, 90))
