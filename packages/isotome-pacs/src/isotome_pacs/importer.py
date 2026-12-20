from __future__ import annotations
from isotome_core.messages import message as _msg

import shutil
import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from isotome_core.dicom_scanner import DicomFolderScanner
from isotome_core.series_import import merge_import_snapshot
from isotome_core.model import DicomFolderScanSnapshot
from isotome_pacs.client import DicomWebClient, PacsError, check_cancel
if TYPE_CHECKING:
    from isotome_pacs.dimse_client import DimseClient


@dataclass
class PacsImportResult:
    folder: Path
    snapshot: DicomFolderScanSnapshot

    def discard(self):
        shutil.rmtree(self.folder, ignore_errors=True)


def import_series(client: DicomWebClient | DimseClient, selections: list[dict], root: Path, progress, *, base_series=None) -> PacsImportResult:
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="import-", dir=root))
    try:
        if client.profile.protocol == 'dimse':
            count = client.retrieve_series(selections, folder, progress)
        else:
            requests = []
            for series in selections:
                check_cancel(client.cancel)
                progress(0, _msg('text.0334'))
                instances = client.instance_uids(series["studyUid"], series["uid"])
                expected = str(series.get("instances", ""))
                if expected.isdigit() and int(expected) != len(instances):
                    raise PacsError(_msg('text.0335'))
                requests.extend((series["studyUid"], series["uid"], sop) for sop in instances)
            for index, (study, series, sop) in enumerate(requests):
                client.download_instance(study, series, sop, folder / f"{index:06d}.dcm")
                progress((index + 1) / len(requests), _msg('text.0336', value1=index + 1, value2=len(requests)))
            count = len(requests)
        # There is no consumer for partial lists after retrieval. Keep
        # cancellation between files without regrouping the entire prefix.
        from isotome_pacs._pixel_transport import validate_payload
        snapshot = next(DicomFolderScanner().scan(
            folder, can_publish=lambda: False, cancelled=client.cancel.is_set,
            validate_payload=partial(validate_payload, cancel=client.cancel)))
        check_cancel(client.cancel)
        if snapshot.dicom_file_count != count or snapshot.skipped_file_count:
            raise PacsError(_msg('text.0337'))
        snapshot = merge_import_snapshot(snapshot, base_series if base_series is not None else {})
        check_cancel(client.cancel)
        return PacsImportResult(folder, snapshot)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
