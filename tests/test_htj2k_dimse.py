"""Real loopback C-GET. C-STORE travels in the reverse direction on the same association."""
from contextlib import contextmanager

import numpy as np
import pytest
from pydicom import dcmread
from pydicom.uid import (
    CTImageStorage, ExplicitVRLittleEndian, HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL,
    MRImageStorage, PositronEmissionTomographyImageStorage, generate_uid,
)
from pynetdicom import AE, evt
from pynetdicom.sop_class import StudyRootQueryRetrieveInformationModelGet as GET

from isotome_core.codec_check import htj2k_sample
from isotome_core.pixel_codecs import decode_pixels
from isotome_pacs.client import PacsError
from isotome_pacs.dimse_client import DimseEndpoint, dimse_c_get_series

STUDY, SERIES = generate_uid(), generate_uid()
SYNTAXES = [HTJ2KLossless, HTJ2KLosslessRPCL, HTJ2K]


def image(syntax, sop_class=CTImageStorage):
    ds = htj2k_sample(HTJ2KLosslessRPCL if syntax == ExplicitVRLittleEndian else syntax)
    ds.StudyInstanceUID, ds.SeriesInstanceUID = STUDY, SERIES
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = sop_class
    ds.Modality = {CTImageStorage: "CT", MRImageStorage: "MR", PositronEmissionTomographyImageStorage: "PT"}[sop_class]
    if syntax == ExplicitVRLittleEndian:
        ds.decompress(generate_instance_uid=False)
    return ds


@contextmanager
def peer(sop_class, syntaxes, instances):
    def get(event):
        assert event.identifier.StudyInstanceUID == STUDY and event.identifier.SeriesInstanceUID == SERIES
        yield len(instances)
        for instance in instances:
            yield 0xFF00, instance

    ae = AE(ae_title="HTJLAB")
    ae.add_supported_context(GET)
    ae.add_supported_context(sop_class, syntaxes, scu_role=False, scp_role=True)
    server = ae.start_server(("127.0.0.1", 0), block=False, evt_handlers=[(evt.EVT_C_GET, get)])
    try:
        yield DimseEndpoint("127.0.0.1", server.server_address[1], "HTJLAB", "READER", timeout_seconds=5)
    finally:
        server.shutdown()
        ae.shutdown()


def retrieve(endpoint, folder):
    return dimse_c_get_series(
        endpoint, study_instance_uid=STUDY, series_instance_uid=SERIES, output_dir=folder,
    )


@pytest.mark.parametrize("sop_class,syntaxes", [
    (CTImageStorage, [ExplicitVRLittleEndian, *SYNTAXES]),
    (MRImageStorage, [*SYNTAXES, ExplicitVRLittleEndian]),
    *((PositronEmissionTomographyImageStorage, [syntax]) for syntax in SYNTAXES),
])
def test_receive_original_codestreams(tmp_path, sop_class, syntaxes):
    datasets = [image(syntax, sop_class) for syntax in syntaxes]
    with peer(sop_class, syntaxes, datasets) as endpoint:
        assert retrieve(endpoint, tmp_path) == len(datasets)
    received = {ds.SOPInstanceUID: ds for ds in map(dcmread, tmp_path.glob("*.dcm"))}
    for source in datasets:
        actual = received[source.SOPInstanceUID]
        assert actual.file_meta.TransferSyntaxUID == source.file_meta.TransferSyntaxUID
        assert actual.PixelData == source.PixelData
        np.testing.assert_array_equal(decode_pixels(actual), decode_pixels(source))


def test_failed_store_does_not_become_a_successful_partial_series(tmp_path):
    # The peer cannot send the second instance using the agreed storage syntax.
    datasets = [image(ExplicitVRLittleEndian), image(HTJ2KLosslessRPCL)]
    with peer(CTImageStorage, [ExplicitVRLittleEndian], datasets) as endpoint:
        with pytest.raises(PacsError):
            retrieve(endpoint, tmp_path)
    assert not list(tmp_path.iterdir())


def test_wrong_series_is_never_written(tmp_path):
    ds = image(ExplicitVRLittleEndian)
    ds.SeriesInstanceUID = generate_uid()
    with peer(CTImageStorage, [ExplicitVRLittleEndian], [ds]) as endpoint:
        with pytest.raises(PacsError):
            retrieve(endpoint, tmp_path)
    assert not list(tmp_path.iterdir())


def test_duplicate_instance_is_not_a_second_slice(tmp_path):
    ds = image(HTJ2KLosslessRPCL)
    with peer(CTImageStorage, [HTJ2KLosslessRPCL], [ds, ds]) as endpoint:
        with pytest.raises(PacsError):
            retrieve(endpoint, tmp_path)
    assert not list(tmp_path.iterdir())


def test_cancel_does_not_replace_existing_files(tmp_path):
    ds = image(HTJ2KLossless)
    old = tmp_path / f"IM_0001_{ds.SOPInstanceUID}.dcm"
    old.write_bytes(b"existing")
    stop = False

    def progress(received, total):
        nonlocal stop
        stop = received > 0

    with peer(CTImageStorage, [HTJ2KLossless], [ds]) as endpoint:
        with pytest.raises(PacsError):
            dimse_c_get_series(
                endpoint, study_instance_uid=STUDY, series_instance_uid=SERIES, output_dir=tmp_path,
                progress_callback=progress, should_cancel=lambda: stop,
            )
    assert list(tmp_path.iterdir()) == [old] and old.read_bytes() == b"existing"
