"""Verify actual decoded pixels in a frozen application without starting Qt."""
import hashlib
import json
from pathlib import Path

import numpy as np

from isotome_core.pixel_codecs import PLUGINS, decode_pixels, get_decoder


def pixel_digest(pixels):
    # Canonical byte order also makes reports reproducible across hosts.
    return hashlib.sha256(np.asarray(pixels, dtype='<i4').tobytes()).hexdigest()


def verify(directory, output):
    directory, output = Path(directory), Path(output)
    report = {'plugins': {}, 'cases': [], 'passed': False}
    try:
        for uid, plugin in PLUGINS.items():
            if plugin not in get_decoder(uid).available_plugins:
                raise RuntimeError(f'Missing bundled decoder: {uid} / {plugin}')
            report['plugins'][uid] = plugin
        manifest = json.loads((directory / 'manifest.json').read_text())
        if not manifest:
            raise ValueError('Empty codec fixture manifest')
        for case in manifest:
            pixels = decode_pixels(directory / case['file'])
            passed = list(pixels.shape) == case['shape'] and pixel_digest(pixels) == case['sha256']
            report['cases'].append({'file': case['file'], 'passed': passed})
            if not passed:
                raise ValueError(f"Pixel mismatch: {case['file']}")
        report['htj2kMaxAbsErrors'] = verify_htj2k(decode_pixels)
        report['passed'] = True
    except Exception as error:
        report['error'] = str(error)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    return 0 if report['passed'] else 1


def htj2k_sample(syntax):
    """One synthetic 12-bit CT ramp for offline verification in both packaged hosts."""
    from base64 import b64decode

    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.encaps import encapsulate
    from pydicom.uid import CTImageStorage, HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL, generate_uid

    from isotome_core import _htj2k_vectors as vectors

    data = {HTJ2KLossless: vectors.LOSSLESS, HTJ2KLosslessRPCL: vectors.RPCL, HTJ2K: vectors.IRREVERSIBLE}
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = syntax
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.Modality, ds.PhotometricInterpretation = "CT", "MONOCHROME2"
    ds.Rows = ds.Columns = 64
    ds.SamplesPerPixel = 1
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
    ds.PixelRepresentation = int(syntax == HTJ2KLossless)
    ds.LossyImageCompression = "01" if syntax == HTJ2K else "00"
    ds.PixelData = encapsulate([b64decode(data[syntax])])
    ds["PixelData"].is_undefined_length = True
    return ds


def verify_htj2k(decode):
    """Test the host's real decoder against synthetic signed/unsigned ramps.

    The error bound is specific to this irreversible fixture. A UID ending
    in .203 alone does not establish that a particular frame is lossy.
    """
    from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL

    errors = {}
    for syntax in (HTJ2KLossless, HTJ2KLosslessRPCL, HTJ2K):
        pixels = decode(htj2k_sample(syntax))
        expected = np.arange(4096, dtype=np.uint16).reshape(64, 64)
        if syntax == HTJ2KLossless:
            expected = expected.astype(np.int16) - 2048
        if pixels.shape != expected.shape or pixels.dtype != expected.dtype:
            raise ValueError(f"HTJ2K shape or dtype mismatch: {syntax}")
        error = int(np.abs(pixels.astype(np.int32) - expected).max())
        if (syntax != HTJ2K and error != 0) or (syntax == HTJ2K and not 0 < error <= 4):
            raise ValueError(f"HTJ2K pixel mismatch: {syntax} (max error {error})")
        errors[str(syntax)] = error
    return errors
