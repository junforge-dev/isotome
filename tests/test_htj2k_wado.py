"""A 406 can be retried once with lossless HTJ2K. Other failures must not be retried."""
from email.message import Message
from io import BytesIO
from urllib.error import HTTPError

import pytest
from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL, ExplicitVRLittleEndian

from isotome_core.codec_check import htj2k_sample
from isotome_core.pixel_codecs import decode_pixels
from isotome_pacs.client import DicomWebClient, PacsError
from isotome_pacs.config import PacsProfile
from isotome_pacs.dicomweb import DICOMWEB_DICOM_ACCEPT_HEADER

STUDY, SERIES, SOP = "1.2.3", "1.2.3.1", "1.2.3.1.1"


def client_with_responses(*responses):
    client = DicomWebClient(PacsProfile(id="test", name="test", url="http://127.0.0.1"))
    requests = []
    queue = iter(responses)

    def fetch(request, *, timeout):
        requests.append(request.get_header("Accept"))
        response = next(queue)
        if isinstance(response, int):
            raise HTTPError(request.full_url, response, "failed", Message(), None)
        return response

    client.opener.open = fetch
    return client, requests


def response(syntax, *, sop=SOP, multipart=True):
    ds = htj2k_sample(syntax)
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.SOPInstanceUID = STUDY, SERIES, sop
    out = BytesIO()
    ds.save_as(out, enforce_file_format=True)
    content = out.getvalue()
    if multipart:
        content = b"--part\r\nContent-Type: application/dicom\r\n\r\n" + content + b"\r\n--part--\r\n"
    result = BytesIO(content)
    result.headers = Message()
    result.headers["Content-Length"] = str(len(content))
    result.headers["Content-Type"] = ('multipart/related; type="application/dicom"; boundary=part'
                                      if multipart else "application/dicom")
    result.status = 200
    return result


@pytest.mark.parametrize("syntax", [HTJ2KLossless, HTJ2KLosslessRPCL])
def test_wado_offers_native_first_and_lossless_htj2k_in_one_request(tmp_path, syntax):
    payload = response(syntax, multipart=False)
    expected = payload.getvalue()
    client, requests = client_with_responses(payload)
    dest = tmp_path / "image.dcm"
    client.download_instance(STUDY, SERIES, SOP, dest)
    assert len(requests) == 1 and dest.read_bytes() == expected
    assert requests[0].split(",")[0].endswith("transfer-syntax=" + ExplicitVRLittleEndian)
    assert DICOMWEB_DICOM_ACCEPT_HEADER.startswith("application/dicom, ")
    for accept in (requests[0], DICOMWEB_DICOM_ACCEPT_HEADER):
        assert HTJ2K not in accept and "*" not in accept
        for uid in (HTJ2KLossless, HTJ2KLosslessRPCL):
            assert f'multipart/related; type="application/dicom"; transfer-syntax={uid}' in accept
        assert all(option.count("transfer-syntax=") <= 1 for option in accept.split(","))


@pytest.mark.parametrize("syntax", [HTJ2KLossless, HTJ2KLosslessRPCL])
def test_wado_retries_with_only_lossless_htj2k(tmp_path, syntax):
    client, requests = client_with_responses(406, response(syntax, multipart=syntax == HTJ2KLossless))
    dest = tmp_path / "image.dcm"
    client.download_instance(STUDY, SERIES, SOP, dest)
    assert len(requests) == 2
    assert ExplicitVRLittleEndian in requests[0] and ExplicitVRLittleEndian not in requests[1]
    assert all(uid in requests[1] for uid in [HTJ2KLossless, HTJ2KLosslessRPCL])
    assert HTJ2K not in requests[1] and "*" not in requests[1]
    assert decode_pixels(dest)[-1, -1] == (2047 if syntax == HTJ2KLossless else 4095)


@pytest.mark.parametrize("status", [401, 403, 404, 500])
def test_no_format_retry_on_other_http_errors(tmp_path, status):
    client, requests = client_with_responses(status)
    with pytest.raises(PacsError):
        client.download_instance(STUDY, SERIES, SOP, tmp_path / "image.dcm")
    assert len(requests) == 1


@pytest.mark.parametrize("failure", ["format", "identity", "second406"])
def test_rejects_wrong_transfer_syntax_and_wrong_instance_on_retry(tmp_path, failure):
    attempt = 406
    if failure == "format":
        attempt = response(HTJ2K)
    elif failure == "identity":
        attempt = response(HTJ2KLossless, sop="1.2.3.4")
    client, requests = client_with_responses(406, attempt)
    dest = tmp_path / "image.dcm"
    dest.write_bytes(b"existing")
    with pytest.raises(PacsError):
        client.download_instance(STUDY, SERIES, SOP, dest)
    assert len(requests) == 2
    assert dest.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [dest]


def test_cancel_between_requests_never_opens_retry(tmp_path):
    from isotome_pacs.client import Cancelled

    client, requests = client_with_responses(406)
    original = client.opener.open

    def cancel_after_request(*args, **kwargs):
        client.cancel.set()
        return original(*args, **kwargs)

    client.opener.open = cancel_after_request
    with pytest.raises(Cancelled):
        client.download_instance(STUDY, SERIES, SOP, tmp_path / "image.dcm")
    assert len(requests) == 1 and not list(tmp_path.iterdir())
