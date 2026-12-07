"""NRRD / Slicer labelmap exchange, in patient LPS coordinates.

Supported subset: 3D scalar images and 3D/4D binary Slicer segmentations;
attached or single-file detached raw/gzip payloads. Unsupported encodings and
non-spatial axes are rejected explicitly. No image interpolation is implicit.
"""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import gzip
import math
import os
import re
import tempfile
from typing import BinaryIO
import zlib

import numpy as np

from radforge_core.errors import RadForgeValueError
from radforge_core.segmentation_masks import mask_record
from radforge_core.utils import MAX_MASK_VOXELS
from radforge_core.messages import message as _msg

_MAX_SCALAR_VOXELS = 256_000_000
_MAX_SCALAR_BYTES = 4 * 1024**3
_MAX_SCALAR_HEADER = 1024**2
_SCALAR_CHUNK = 64 * 1024
_SCALAR_TYPE_NAMES = {
    "i1": ("int8", "int8_t", "signed char", "char"),
    "u1": ("uint8", "uint8_t", "unsigned char", "uchar"),
    "i2": ("int16", "int16_t", "short", "short int", "signed short", "signed short int"),
    "u2": ("uint16", "uint16_t", "ushort", "unsigned short", "unsigned short int"),
    "i4": ("int32", "int32_t", "int", "signed int"),
    "u4": ("uint32", "uint32_t", "uint", "unsigned int"),
    "i8": ("int64", "int64_t", "longlong", "long long", "long long int", "signed long long", "signed long long int"),
    "u8": ("uint64", "uint64_t", "ulonglong", "unsigned long long", "unsigned long long int"),
    "f4": ("float",), "f8": ("double",),
}
_SCALAR_DTYPES = {name: np.dtype(dtype) for dtype, names in _SCALAR_TYPE_NAMES.items() for name in names}
_SCALAR_FIELDS = {
    "type", "dimension", "space", "space dimension", "sizes", "space directions",
    "space origin", "space units", "kinds", "endian", "encoding", "content", "sample units",
}

_TYPES = {name: code for names, code in [
    (("uchar", "unsigned char", "uint8", "uint8_t"), "u1"),
    (("char", "signed char", "int8", "int8_t"), "i1"),
    (("short", "short int", "signed short", "int16", "int16_t"), "i2"),
    (("ushort", "unsigned short", "uint16", "uint16_t"), "u2"),
    (("int", "signed int", "int32", "int32_t"), "i4"),
    (("uint", "unsigned int", "uint32", "uint32_t"), "u4"),
    (("float",), "f4"), (("double",), "f8")
] for name in names}


@dataclass(frozen=True, slots=True)
class ScalarNrrdVolume:
    """Attached 3D scalar volume paired with an (I, J, K) -> LPS affine."""

    data: np.ndarray
    ijk_to_lps: np.ndarray
    fields: dict[str, str]


@dataclass(frozen=True, slots=True)
class ExchangeLimits:
    """Bounds enforced before allocating pixel buffers during NRRD exchange."""

    max_voxels: int = MAX_MASK_VOXELS
    max_uncompressed_bytes: int = 1024**3
    max_header_bytes: int = 1024**2

    def __post_init__(self) -> None:
        for field_name, value in (
            ("max_voxels", self.max_voxels),
            ("max_uncompressed_bytes", self.max_uncompressed_bytes),
            ("max_header_bytes", self.max_header_bytes),
        ):
            if type(value) is not int or value <= 0:
                raise RadForgeValueError(
                    "nrrd.invalid_limits",
                    field=field_name,
                    value=value,
                )


DEFAULT_EXCHANGE_LIMITS = ExchangeLimits()


def _invalid():
    return RadForgeValueError("nrrd.invalid")


def read_nrrd(path, *, limits: ExchangeLimits | None = None):
    """Return C-order (k,j,i[,layer]) data, LPS affine and header fields."""
    active_limits = DEFAULT_EXCHANGE_LIMITS if limits is None else limits
    path = Path(path)
    with path.open("rb") as stream:
        if stream.readline(32).strip() not in [f"NRRD000{i}".encode() for i in range(1, 6)]:
            raise _invalid()
        header, total = {}, 0
        while True:
            line = stream.readline(active_limits.max_header_bytes + 1)
            total += len(line)
            if total > active_limits.max_header_bytes or not line:
                raise RadForgeValueError(
                    "nrrd.header_limit_exceeded",
                    max_header_bytes=active_limits.max_header_bytes,
                ) if total > active_limits.max_header_bytes else _invalid()
            line = line.decode("utf-8").strip()
            if not line:
                break
            if line.startswith("#"):
                continue
            delimiter = ":=" if ":=" in line else ":"
            if delimiter not in line:
                raise _invalid()
            key, value = line.split(delimiter, 1)
            if key in header:
                raise _invalid()
            header[key] = value.strip()
        try:
            sizes = tuple(map(int, header["sizes"].split()))
            ndim = int(header["dimension"])
            if ndim not in (3, 4) or len(sizes) != ndim or min(sizes) <= 0:
                raise _invalid()
            voxel_count = math.prod(sizes)
            if voxel_count > active_limits.max_voxels:
                raise RadForgeValueError(
                    "nrrd.voxel_limit_exceeded",
                    voxels=voxel_count,
                    max_voxels=active_limits.max_voxels,
                )
            dtype = np.dtype(_TYPES[header["type"]])
            endian = header.get("endian", "little")
            if endian not in ("little", "big"):
                raise _invalid()
            dtype = dtype.newbyteorder("<" if endian == "little" else ">")
            if any(int(header.get(k, "0")) != 0 for k in ("byte skip", "line skip")):
                raise _invalid()
            length = voxel_count * dtype.itemsize
            if length > active_limits.max_uncompressed_bytes:
                raise RadForgeValueError(
                    "nrrd.byte_limit_exceeded",
                    bytes=length,
                    max_uncompressed_bytes=active_limits.max_uncompressed_bytes,
                )
            detached = header.get("data file", header.get("datafile"))
            source = stream
            if detached:
                # Detached payloads must remain beside their header; never
                # interpret LIST, URL, absolute or parent-traversing paths.
                relative = Path(detached.strip('"'))
                candidate = (path.parent / relative).resolve()
                if relative.is_absolute() or not candidate.is_relative_to(path.parent.resolve()) or not candidate.is_file():
                    raise _invalid()
                source = candidate.open("rb")
            try:
                encoding = header["encoding"].lower()
                if encoding in ("gzip", "gz"):
                    with gzip.GzipFile(fileobj=source) as decoded:
                        payload = decoded.read(length + 1)
                elif encoding == "raw":
                    payload = source.read(length + 1)
                else:
                    raise _invalid()
            finally:
                if source is not stream:
                    source.close()
            if len(payload) != length:
                raise _invalid()
            tokens = re.findall(r"\([^)]*\)|none", header["space directions"], re.I)
            if len(tokens) != ndim:
                raise _invalid()
            spatial = [i for i, t in enumerate(tokens) if t.lower() != "none"]
            if len(spatial) != 3 or (ndim == 4 and (spatial != [1, 2, 3] or header.get("kinds", "").split()[0] != "list")):
                raise _invalid()
            directions = np.array([[float(v) for v in tokens[i][1:-1].split(",")] for i in spatial])
            origin = np.array([float(v) for v in header["space origin"].strip("()").split(",")])
            if directions.shape != (3, 3) or origin.shape != (3,):
                raise _invalid()
            affine = np.eye(4)
            affine[:3, :3], affine[:3, 3] = directions[::-1].T, origin
            space = header["space"].lower()
            if space in ("right-anterior-superior", "ras"):
                affine = np.diag([-1, -1, 1, 1]) @ affine
            elif space not in ("left-posterior-superior", "lps"):
                raise _invalid()
            if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-12:
                raise _invalid()
            if "space units" in header and re.findall(r'"([^"]+)"', header["space units"]) != ["mm"] * 3:
                raise _invalid()
            return np.frombuffer(payload, dtype).reshape(sizes[::-1]), affine, header
        except (KeyError, IndexError, TypeError, OverflowError) as error:
            raise _invalid() from error


def write_nrrd(
    path,
    pixels,
    affine,
    *,
    metadata=None,
    cancelled=lambda: False,
    compression_level=9,
    limits: ExchangeLimits | None = None,
):
    active_limits = DEFAULT_EXCHANGE_LIMITS if limits is None else limits
    pixels, affine = np.asarray(pixels), np.asarray(affine, float)
    if pixels.ndim not in (3, 4) or affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise _invalid()
    if any(size <= 0 for size in pixels.shape):
        raise _invalid()
    voxel_count = math.prod(pixels.shape)
    if voxel_count > active_limits.max_voxels:
        raise RadForgeValueError(
            "nrrd.voxel_limit_exceeded",
            voxels=voxel_count,
            max_voxels=active_limits.max_voxels,
        )
    dtype = np.dtype(pixels.dtype).newbyteorder("<")
    byte_count = voxel_count * dtype.itemsize
    if byte_count > active_limits.max_uncompressed_bytes:
        raise RadForgeValueError(
            "nrrd.byte_limit_exceeded",
            bytes=byte_count,
            max_uncompressed_bytes=active_limits.max_uncompressed_bytes,
        )
    kind = {"u1": "unsigned char", "i1": "signed char", "i2": "short", "u2": "unsigned short",
            "i4": "int", "u4": "unsigned int", "f4": "float", "f8": "double"}.get(dtype.str[1:])
    if kind is None:
        raise _invalid()
    vector = lambda v: "(" + ",".join(format(float(x), ".17g") for x in v) + ")"
    directions = " ".join(vector(affine[:3, i]) for i in (2, 1, 0))
    layered = pixels.ndim == 4  # C array is k,j,i,layer; NRRD list axis first.
    lines = ["NRRD0005", f"type: {kind}", f"dimension: {pixels.ndim}",
        "space: left-posterior-superior", "sizes: " + " ".join(map(str, pixels.shape[::-1])),
        "space directions: " + ("none " if layered else "") + directions,
        "kinds: " + ("list " if layered else "") + "domain domain domain",
        "endian: little", "encoding: gzip", 'space units: "mm" "mm" "mm"',
        "space origin: " + vector(affine[:3, 3])]
    for key, value in (metadata or {}).items():
        if any(c in str(key) + str(value) for c in "\r\n"):
            raise _invalid()
        lines.append(f"{key}:={value}")
    header_bytes = ("\n".join(lines) + "\n\n").encode("utf-8")
    if len(header_bytes) > active_limits.max_header_bytes:
        raise RadForgeValueError(
            "nrrd.header_limit_exceeded",
            max_header_bytes=active_limits.max_header_bytes,
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".nrrd-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(header_bytes)
            with gzip.GzipFile(fileobj=file, mode="wb", mtime=0, compresslevel=compression_level) as compressed:
                for slab in pixels:
                    if cancelled():
                        raise InterruptedError()
                    compressed.write(np.asarray(slab, dtype=dtype).tobytes(order="C"))
            file.flush()
            os.fsync(file.fileno())
        if cancelled():
            raise InterruptedError()
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def write_segmentation(path, volume, records, evaluations, *, cancelled=lambda: False):
    records = [r for r in records if r["kind"] == "segmentation"]
    if not records or not any(evaluations[r["id"]].mask.any() for r in records):
        raise ValueError(_msg("results.noResults"))
    results = [evaluations[r["id"]] for r in records]
    low = np.min([r.offset for r in results], axis=0)
    high = np.max([r.offset + r.mask.shape for r in results], axis=0)
    if math.prod(high-low) * len(records) > MAX_MASK_VOXELS:
        raise ValueError(_msg("seg.tooLarge"))
    data = np.zeros((*tuple(high-low), len(records)), np.uint8)
    metadata = {"Segmentation_SourceRepresentation": "Binary labelmap",
        "Segmentation_ContainedRepresentationNames": "Binary labelmap|",
        "Segmentation_ReferenceImageExtentOffset": "0 0 0",
        "VoxPlane_SourceSeriesUID": volume.series_uid}
    for n, (record, result) in enumerate(zip(records, results)):
        if cancelled():
            raise InterruptedError()
        if not np.allclose(result.geometry.voxel_to_patient, volume.geometry.voxel_to_patient, atol=1e-5, rtol=0):
            raise ValueError(_msg("results.geometryMismatch"))
        offset = result.offset-low
        data[(*[slice(int(a), int(a+b)) for a, b in zip(offset, result.mask.shape)], n)] = result.mask
        rgb = record["color"].lstrip("#")
        fields = {"ID": record["id"], "Name": record["name"], "NameAutoGenerated": "0",
            "Color": " ".join(str(int(rgb[i:i+2], 16)/255) for i in (0, 2, 4)),
            "ColorAutoGenerated": "0", "Layer": str(n), "LabelValue": "1",
            "Extent": " ".join(str(int(v)) for a,b in zip(offset[::-1], result.mask.shape[::-1]) for v in (a,a+b-1))}
        metadata.update({f"Segment{n}_{k}": v for k,v in fields.items()})
    affine = volume.geometry.voxel_to_patient.copy()
    affine[:3, 3] = (affine @ [*low, 1])[:3]
    write_nrrd(path, data, affine, metadata=metadata, cancelled=cancelled)


def read_segmentation(path, volume, *, phase=None, cancelled=lambda: False):
    data, affine, header = read_nrrd(path)
    if cancelled():
        raise InterruptedError()
    # Older exports use the previous product name; keep source-series checks intact.
    uid = header.get("VoxPlane_SourceSeriesUID", header.get("Voxenra_SourceSeriesUID"))
    if uid and uid != volume.series_uid:
        raise ValueError(_msg("results.geometryMismatch"))
    if header.get("Segmentation_SourceRepresentation", "Binary labelmap") != "Binary labelmap" or data.dtype.kind not in "ui":
        raise _invalid()
    transform = volume.geometry.patient_to_voxel @ affine
    steps = np.rint(transform[:3, :3]).astype(int)
    origin = np.rint(transform[:3, 3]).astype(int)
    if (not np.allclose(transform[:3, :3], steps, atol=1e-4, rtol=0)
            or not np.array_equal(steps.T @ steps, np.eye(3))
            or not np.allclose(transform[:3, 3], origin, atol=1e-3, rtol=0)):
        raise ValueError(_msg("nrrd.gridMismatch"))
    indices = sorted({int(m.group(1)) for key in header if (m := re.fullmatch(r"Segment(\d+)_ID", key))})
    if indices:
        specifications = [(n, int(header[f"Segment{n}_Layer"]), int(header[f"Segment{n}_LabelValue"])) for n in indices]
    else:
        if data.ndim != 3:
            raise _invalid()
        labels = np.unique(data)
        specifications = [(i, 0, int(v)) for i,v in enumerate(labels[labels != 0])]
    if not specifications or len(specifications) > 256:
        raise _invalid()
    records, evaluations, budget = [], {}, 0
    for n, layer, label in specifications:
        if cancelled():
            raise InterruptedError()
        if label <= 0 or layer < 0 or layer >= (data.shape[-1] if data.ndim == 4 else 1):
            raise _invalid()
        mask = (data[..., layer] if data.ndim == 4 else data) == label
        axes = np.argmax(abs(steps), axis=1)
        mask = mask.transpose(tuple(axes))
        offset = origin.copy()
        for axis, source_axis in enumerate(axes):
            if steps[axis, source_axis] < 0:
                mask = np.flip(mask, axis)
                offset[axis] -= mask.shape[axis]-1
        if np.any(offset < 0) or np.any(offset + mask.shape > volume.modality_pixels.shape):
            # Slicer may pad its labelmap. Only empty out-of-image padding may
            # be discarded; never truncate foreground outside the reference.
            lo, hi = np.maximum(0, -offset), np.minimum(mask.shape, np.array(volume.modality_pixels.shape)-offset)
            if np.any(hi <= lo):
                raise ValueError(_msg("nrrd.gridMismatch"))
            crop = mask[tuple(slice(a,b) for a,b in zip(lo,hi))]
            if crop.sum() != mask.sum():
                raise ValueError(_msg("nrrd.gridMismatch"))
            mask, offset = crop, offset+lo
        colors = np.array(list(map(float, header.get(f"Segment{n}_Color", "0.93 0.33 0.93").split())))
        if colors.shape != (3,) or not np.isfinite(colors).all() or np.any((colors<0)|(colors>1)):
            raise _invalid()
        color = "#" + "".join(f"{int(round(v*255)):02x}" for v in colors)
        record, evaluation = mask_record(volume, mask, offset,
            name=header.get(f"Segment{n}_Name", f"Label {label}"), color=color,
            phase=phase, allow_empty=True, mask_origin="nrrd")
        budget += record["mask"].size
        if budget > MAX_MASK_VOXELS:
            raise ValueError(_msg("seg.tooLarge"))
        records.append(record)
        evaluations[record["id"]] = evaluation
    return records, evaluations


def _scalar_error(detail: str) -> RadForgeValueError:
    return RadForgeValueError("nrrd.invalid", detail=detail)


def _scalar_byte_count(
    shape: tuple[int, ...], dtype: np.dtype, limits: ExchangeLimits, *, max_total_bytes: int = _MAX_SCALAR_BYTES
) -> int:
    if len(shape) != 3 or any(n <= 0 for n in shape):
        raise _scalar_error("Scalar NRRD requires three positive sizes.")
    count = math.prod(shape)
    size = count * dtype.itemsize
    if count > min(limits.max_voxels, _MAX_SCALAR_VOXELS):
        raise _scalar_error("NRRD voxel limit exceeded before allocation.")
    if size > min(limits.max_uncompressed_bytes, max_total_bytes):
        raise _scalar_error("NRRD uncompressed byte limit exceeded before allocation.")
    return size


def _scalar_corners(shape: tuple[int, ...], affine: np.ndarray) -> np.ndarray:
    indices = np.array([(*ijk, 1) for ijk in product(*((0, n - 1) for n in shape[::-1]))], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        corners = (indices @ affine.T)[:, :3]
    if not np.all(np.isfinite(corners)):
        raise _scalar_error("NRRD grid corners must be finite.")
    return corners


def _scalar_affine(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    affine = np.asarray(value, dtype=np.float64)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)) or not np.array_equal(affine[3], [0, 0, 0, 1]):
        raise _scalar_error("NRRD requires a finite homogeneous 4x4 affine.")
    axes = affine[:3, :3]
    lengths = np.hypot.reduce(axes, axis=0)
    if np.any(lengths == 0) or not np.all(np.isfinite(lengths)):
        raise _scalar_error("NRRD grid axes must be finite and nonzero.")
    unit = axes / lengths
    if not np.allclose(unit.T @ unit, np.eye(3), rtol=0, atol=1e-6):
        raise _scalar_error("NRRD grid must be orthogonal; shear is unsupported.")
    _scalar_corners(shape, affine)
    return affine


def _scalar_space_sign(space: str) -> np.ndarray:
    space = space.lower()
    if space in ("lps", "left-posterior-superior"):
        return np.array([1, 1, 1])
    if space in ("ras", "right-anterior-superior"):
        return np.array([-1, -1, 1])
    raise _scalar_error("NRRD space must explicitly be LPS or RAS.")


def _scalar_vectors(text: str, count: int) -> np.ndarray:
    parts = re.findall(r"\([^()]*\)", text)
    if len(parts) != count or re.sub(r"\([^()]*\)", "", text).strip():
        raise _scalar_error("NRRD requires explicit three-component spatial vectors.")
    try:
        values = np.array([[float(v) for v in part[1:-1].split(",")] for part in parts], dtype=np.float64)
    except ValueError as exc:
        raise _scalar_error("Invalid NRRD spatial vector.") from exc
    if values.shape != (count, 3) or not np.all(np.isfinite(values)):
        raise _scalar_error("NRRD spatial vectors must have three finite components.")
    return values


def _scalar_parse_header(header: bytes) -> dict[str, str]:
    try:
        text = header.decode("ascii").replace("\r\n", "\n")
    except UnicodeError as exc:
        raise _scalar_error("NRRD header must be ASCII.") from exc
    if re.search(r"[\x00-\x08\x0b-\x1f\x7f]", text):
        raise _scalar_error("NRRD header contains an unsupported control character.")
    lines = text.split("\n")
    if not lines or lines[0] not in ("NRRD0004", "NRRD0005"):
        raise _scalar_error("Only spatial NRRD versions 4 and 5 are supported.")
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if not line or line.startswith("#"):
            continue
        if ":=" in line and line.index(":=") == line.index(":"):
            key, value = line.split(":=", 1)
            key += ":="
            if key == ":=":
                raise _scalar_error("Empty NRRD custom key.")
        else:
            key, separator, value = line.partition(":")
            key = key.lower()
            value = value.strip()
            if not separator or key not in _SCALAR_FIELDS:
                raise _scalar_error("Unsupported NRRD field (detached data, skips and nonspatial axes are prohibited).")
        if key in fields:
            raise _scalar_error("Duplicate NRRD field.")
        fields[key] = value
    return fields


def _scalar_layout(
    fields: dict[str, str], limits: ExchangeLimits, *, max_total_bytes: int = _MAX_SCALAR_BYTES
) -> tuple[tuple[int, ...], np.dtype, np.ndarray, int]:
    required = {"type", "dimension", "sizes", "encoding", "space", "space directions", "space origin"}
    if not required <= fields.keys():
        raise _scalar_error("Missing required NRRD scalar or geometry field.")
    if fields["dimension"] != "3" or fields.get("space dimension", "3") != "3":
        raise _scalar_error("Only scalar three-dimensional NRRD is supported.")
    sizes = fields["sizes"].split()
    if len(sizes) != 3 or any(not re.fullmatch(r"[0-9]{1,10}", size) for size in sizes):
        raise _scalar_error("NRRD sizes must be three bounded positive integers.")
    shape = tuple(int(size) for size in sizes[::-1])
    dtype = _SCALAR_DTYPES.get(fields["type"].lower())
    if dtype is None:
        raise _scalar_error("Unsupported NRRD scalar type.")
    endian = fields.get("endian", "")
    if (dtype.itemsize > 1 and endian not in ("little", "big")) or (endian and endian not in ("little", "big")):
        raise _scalar_error("NRRD multi-byte scalars require explicit little or big endian.")
    dtype = dtype.newbyteorder(">" if endian == "big" else "<")
    size = _scalar_byte_count(shape, dtype, limits, max_total_bytes=max_total_bytes)
    if fields["encoding"].lower() not in ("raw", "gzip", "gz"):
        raise _scalar_error("Only attached raw/gzip NRRD is supported.")
    if "kinds" in fields:
        kinds = fields["kinds"].lower().split()
        if len(kinds) != 3 or any(kind not in ("domain", "space") for kind in kinds):
            raise _scalar_error("NRRD list/vector/nonspatial axes are unsupported.")
    if "space units" in fields and fields["space units"].split() != ['"mm"'] * 3:
        raise _scalar_error("NRRD exchange space units must be mm.")
    affine = np.eye(4, dtype=np.float64)
    sign = _scalar_space_sign(fields["space"])
    affine[:3, :3] = sign[:, None] * _scalar_vectors(fields["space directions"], 3).T
    affine[:3, 3] = sign * _scalar_vectors(fields["space origin"], 1)[0]
    return shape, dtype, _scalar_affine(affine, shape), size


def _scalar_read_header(stream: BinaryIO, limits: ExchangeLimits) -> bytes:
    cap = min(limits.max_header_bytes, _MAX_SCALAR_HEADER)
    header = bytearray()
    while True:
        line = stream.readline(cap - len(header) + 1)
        if not line or len(header) + len(line) > cap:
            raise _scalar_error("NRRD header is truncated or exceeds its byte limit.")
        header.extend(line)
        if line in (b"\n", b"\r\n"):
            return bytes(header)


def _scalar_encoded_cap(size: int, header_size: int, *, max_total_bytes: int = _MAX_SCALAR_BYTES) -> int:
    return min(max_total_bytes - header_size, size + max(_SCALAR_CHUNK, size // 1000))


def _scalar_read_payload(stream: BinaryIO, size: int, encoding: str, cap: int) -> bytearray:
    output = bytearray()
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding != "raw" else None
    consumed = 0
    while True:
        chunk = stream.read(min(_SCALAR_CHUNK, cap - consumed + 1))
        consumed += len(chunk)
        if consumed > cap:
            raise _scalar_error("NRRD compressed payload exceeds its byte limit.")
        if not chunk:
            break
        if decoder is None:
            if len(output) + len(chunk) > size:
                raise _scalar_error("NRRD payload exceeds declared size.")
            output.extend(chunk)
        else:
            if decoder.eof:
                raise _scalar_error("Trailing data or concatenated gzip members are unsupported.")
            while chunk:
                try:
                    decoded = decoder.decompress(chunk, min(_SCALAR_CHUNK, size - len(output) + 1))
                except zlib.error as exc:
                    raise _scalar_error("Invalid gzip payload or checksum.") from exc
                if len(output) + len(decoded) > size:
                    raise _scalar_error("NRRD decompressed payload exceeds declared size.")
                output.extend(decoded)
                if decoder.unused_data:
                    raise _scalar_error("Trailing data or concatenated gzip members are unsupported.")
                chunk = decoder.unconsumed_tail
    if len(output) != size or (decoder is not None and not decoder.eof):
        raise _scalar_error("Truncated NRRD payload.")
    return output


def read_scalar_nrrd(
    path: Path | str,
    *,
    limits: ExchangeLimits | None = None,
    max_total_bytes: int = _MAX_SCALAR_BYTES,
) -> ScalarNrrdVolume:
    """Validate an entire bounded attached scalar NRRD before exposing a voxel ndarray."""
    active_limits = DEFAULT_EXCHANGE_LIMITS if limits is None else limits
    resolved = Path(path)
    with resolved.open("rb") as stream:
        header = _scalar_read_header(stream, active_limits)
        fields = _scalar_parse_header(header)
        shape, dtype, affine, size = _scalar_layout(fields, active_limits, max_total_bytes=max_total_bytes)
        if len(header) + size > max_total_bytes:
            raise _scalar_error("NRRD exceeds the per-file temporary byte ceiling.")
        payload = _scalar_read_payload(
            stream,
            size,
            fields["encoding"].lower(),
            _scalar_encoded_cap(size, len(header), max_total_bytes=max_total_bytes),
        )
    data = np.frombuffer(payload, dtype=dtype).reshape(shape)
    if not dtype.isnative:
        data.byteswap(inplace=True)
        data = data.view(dtype.newbyteorder("="))
    return ScalarNrrdVolume(data, affine, fields)


def _scalar_vector_text(vector: np.ndarray) -> str:
    return "(" + ",".join(format(float(value), ".17g") for value in vector) + ")"


def _scalar_write_header(
    volume: ScalarNrrdVolume,
    limits: ExchangeLimits,
    *,
    max_total_bytes: int = _MAX_SCALAR_BYTES,
) -> tuple[bytes, np.dtype, int, str]:
    data = volume.data
    if not isinstance(data, np.ndarray) or data.dtype.kind + str(data.dtype.itemsize) not in _SCALAR_TYPE_NAMES:
        raise _scalar_error("NRRD data must be a supported scalar NumPy array.")
    size = _scalar_byte_count(data.shape, data.dtype, limits, max_total_bytes=max_total_bytes)
    affine = _scalar_affine(volume.ijk_to_lps, data.shape)
    cap = min(limits.max_header_bytes, _MAX_SCALAR_HEADER)
    supplied: dict[str, str] = {}
    budget = 0
    for key, value in volume.fields.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise _scalar_error("NRRD fields must contain strings.")
        budget += len(key) + len(value) + 3
        if budget > cap or any(c in key + value for c in ("\r", "\n", "\0")):
            raise _scalar_error("NRRD field exceeds header bounds or contains a control character.")
        key = key if key.endswith(":=") else key.lower()
        if key.startswith("#") or key in supplied or (not key.endswith(":=") and key not in _SCALAR_FIELDS):
            raise _scalar_error("Duplicate or unsupported NRRD field.")
        supplied[key] = value
    space = supplied.get("space", "left-posterior-superior")
    sign = _scalar_space_sign(space)
    fields = {
        "type": _SCALAR_TYPE_NAMES[data.dtype.kind + str(data.dtype.itemsize)][0],
        "dimension": "3", "space": space, "sizes": " ".join(str(n) for n in data.shape[::-1]),
        "space directions": " ".join(_scalar_vector_text(sign * affine[:3, i]) for i in range(3)),
        "kinds": "domain domain domain", "endian": "little", "encoding": "raw",
        "space units": '"mm" "mm" "mm"', "space origin": _scalar_vector_text(sign * affine[:3, 3]),
    }
    fields.update(supplied)
    try:
        header = ("NRRD0005\n" + "".join(
            f"{key}{value}\n" if key.endswith(":=") else f"{key}: {value}\n"
            for key, value in fields.items()
        ) + "\n").encode("ascii")
    except UnicodeError as exc:
        raise _scalar_error("NRRD header must be ASCII.") from exc
    if len(header) > cap or len(header) + size > max_total_bytes:
        raise _scalar_error("NRRD header or per-file byte limit exceeded.")
    parsed = _scalar_parse_header(header)
    shape, dtype, encoded_affine, _ = _scalar_layout(parsed, limits, max_total_bytes=max_total_bytes)
    if (shape != data.shape or dtype.newbyteorder("=") != data.dtype.newbyteorder("=")
            or not np.array_equal(encoded_affine, affine)):
        raise _scalar_error("Supplied NRRD fields conflict with array or grid geometry.")
    return header, dtype, size, parsed["encoding"].lower()


def write_scalar_nrrd(
    path: Path | str,
    volume: ScalarNrrdVolume,
    *,
    limits: ExchangeLimits | None = None,
    max_total_bytes: int = _MAX_SCALAR_BYTES,
) -> None:
    """Stream bounded scalar NRRD chunks to a sibling temp file; replace only on success."""
    active_limits = DEFAULT_EXCHANGE_LIMITS if limits is None else limits
    resolved = Path(path)
    header, dtype, size, encoding = _scalar_write_header(volume, active_limits, max_total_bytes=max_total_bytes)
    cap = _scalar_encoded_cap(size, len(header), max_total_bytes=max_total_bytes)
    encoder = zlib.compressobj(wbits=16 + zlib.MAX_WBITS) if encoding != "raw" else None
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=resolved.parent, prefix=".nrrd-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(header)
            written = 0
            iterator = np.nditer(
                volume.data,
                flags=["external_loop", "buffered"],
                op_flags=["readonly"],
                op_dtypes=[dtype],
                order="C",
                buffersize=_SCALAR_CHUNK // dtype.itemsize,
            )
            for chunk in iterator:
                payload = chunk.tobytes()
                if encoder is not None:
                    payload = encoder.compress(payload)
                written += len(payload)
                if written > cap:
                    raise _scalar_error("NRRD encoded payload exceeds its byte limit.")
                stream.write(payload)
            if encoder is not None:
                payload = encoder.flush()
                if written + len(payload) > cap:
                    raise _scalar_error("NRRD encoded payload exceeds its byte limit.")
                stream.write(payload)
        os.replace(temporary, resolved)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def assert_matching_nrrd_grid(
    source_shape: tuple[int, ...],
    source_ijk_to_lps: np.ndarray,
    result_shape: tuple[int, ...],
    result_ijk_to_lps: np.ndarray,
    *,
    tolerance_mm: float = 0.001,
) -> None:
    """Require identical 3D shape and <=tolerance_mm Euclidean distance at all eight corners."""
    if result_shape != source_shape or len(result_shape) != 3:
        raise _scalar_error("Result grid shape does not match the source.")
    first = _scalar_corners(source_shape, _scalar_affine(source_ijk_to_lps, source_shape))
    second = _scalar_corners(result_shape, _scalar_affine(result_ijk_to_lps, result_shape))
    with np.errstate(over="ignore", invalid="ignore"):
        errors = np.hypot.reduce(first - second, axis=1)
    if np.any(errors > tolerance_mm) or not np.all(np.isfinite(errors)):
        raise _scalar_error("Result grid corners differ from source by more than 0.001 mm.")


validate_scalar_nrrd_bytes = _scalar_byte_count
validate_scalar_nrrd_affine = _scalar_affine
read_scalar_nrrd_header = _scalar_read_header
parse_scalar_nrrd_header = _scalar_parse_header
validate_scalar_nrrd_layout = _scalar_layout
read_scalar_nrrd_payload = _scalar_read_payload
scalar_nrrd_encoded_cap = _scalar_encoded_cap
