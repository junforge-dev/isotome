"""Regenerate synthetic codec checks with an independent encoder (developer use only).

Run with imagecodecs==2026.10.10 (OpenJPH 0.32.0) and NumPy. Neither the encoder
nor a network connection is required by the applications or the test suite.
"""
from base64 import b64encode
from pathlib import Path
from textwrap import wrap

import imagecodecs as ic
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def encode(values, bits, *, rpcl=False, lossy=False, rgb=False):
    options = dict(bitspersample=bits, resolutions=4, tlm=True, rgb=rgb,
                   prog_order="RPCL" if rpcl else "LRCP", reversible=not lossy)
    if rpcl:
        options["tilepart"] = ic.HTJ2K.TILEPART.RESOLUTIONS
    if lossy:
        options["level"] = 0.001
    stream = ic.htj2k_encode(values, **options)
    decoded = ic.htj2k_decode(stream)
    error = np.abs(values.astype(np.int32) - decoded).max()
    if lossy:
        assert 0 < error <= 4
    else:
        np.testing.assert_array_equal(values, decoded)
    return stream


def main():
    ramp = np.arange(4096, dtype=np.uint16).reshape(64, 64)
    vectors = {
        "LOSSLESS": encode(ramp.astype(np.int16) - 2048, 12),
        "RPCL": encode(ramp, 12, rpcl=True),
        "IRREVERSIBLE": encode(ramp, 12, lossy=True),
    }
    lines = ['"""Synthetic 64x64 HTJ2K codestreams. See scripts/generate_htj2k_vectors.py."""']
    for name, data in vectors.items():
        lines.extend(["", name + " = ("])
        lines.extend(f'    b"{chunk}"' for chunk in wrap(b64encode(data).decode("ascii"), 88))
        lines.append(")")
    (ROOT / "packages/isotome-core/src/isotome_core/_htj2k_vectors.py").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    extra = ROOT / "tests/htj2k"
    extra.mkdir(exist_ok=True)
    (extra / "reverse.jhc").write_bytes(encode(4095 - ramp, 12, rpcl=True))
    (extra / "signed16.jhc").write_bytes(encode((ramp.astype(np.int32) * 16 - 32768).astype(np.int16), 16))
    (extra / "gray8.jhc").write_bytes(encode(ramp.astype(np.uint8), 8))
    rgb = np.stack([ramp % 256, ramp // 16, 255 - ramp % 256], axis=-1).astype(np.uint8)
    (extra / "rgb.jhc").write_bytes(encode(rgb, 8, rgb=True))


if __name__ == "__main__":
    main()
