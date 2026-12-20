"""PACS has already received every instance. Avoid building discarded partial lists."""
from threading import Event
from types import SimpleNamespace

import pytest

from isotome_core import dicom_scanner
from isotome_pacs.client import Cancelled
from isotome_pacs.importer import import_series
from tests.test_source_integrity import write_ct


class LocalClient:
    profile = SimpleNamespace(protocol='dicomweb')

    def __init__(self):
        self.cancel = Event()

    def instance_uids(self, study, series):
        return list(range(12))

    def download_instance(self, study, series, sop, path):
        write_ct(path, 11 - sop, study=study, series=series)


def receive(client, root):
    selection = [dict(uid='2.25.30', studyUid='2.25.33', instances=12)]
    return import_series(client, selection, root, lambda *args: None)


def test_completed_import_only_groups_once_and_preserves_order(tmp_path, monkeypatch):
    original = dicom_scanner._build_series_from_map
    sizes = []

    def counted(groups, **kwargs):
        sizes.append(sum(len(g) for g in groups.values()))
        return original(groups, **kwargs)

    monkeypatch.setattr(dicom_scanner, '_build_series_from_map', counted)
    result = receive(LocalClient(), tmp_path)
    assert [i.instance_number for i in result.snapshot.series[0].instances] == list(range(1, 13))
    assert sizes == [12]
    result.discard()
    assert not list(tmp_path.iterdir())


def test_cancel_checked_between_received_files_and_rolls_back(tmp_path, monkeypatch):
    client = LocalClient()
    read = dicom_scanner._read_frames
    visited = []

    def cancel_first(path, **kwargs):
        result = read(path, **kwargs)
        visited.append(path)
        client.cancel.set()
        return result

    monkeypatch.setattr(dicom_scanner, '_read_frames', cancel_first)
    with pytest.raises(Cancelled):
        receive(client, tmp_path)
    assert len(visited) == 1
    assert not list(tmp_path.iterdir())
