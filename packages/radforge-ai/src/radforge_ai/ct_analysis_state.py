"""Workspace records for source- and phase-specific CT analysis."""
from math import isfinite

from radforge_ai.ai_tasks import TASKS
from radforge_ai.nodule_detection import validate_candidates


def group_key(volume, phase):
    return f'{volume.series_uid}/{phase}/{volume.fingerprint}'


TASK_IDS = tuple(t['id'] for t in TASKS)
DECISIONS = ('pending', 'accepted', 'dismissed')


def task_runs(group, task):
    if task == 'nodules' and 'nodules' in group:
        return [group['nodules'], *group.get('runs', {}).get(task, [])]
    return group.get('runs', {}).get(task, [])


def selected_run(group, task):
    runs = task_runs(group, task)
    selected = group.get('selectedRuns', {}).get(task)
    if selected is None:
        return runs[-1] if runs else {}
    return next((r for r in runs if r.get('runId', 'legacy') == selected), {})


def review_rows(run, task):
    return run.get("candidates" if task == "nodules" else "lesions", [])


def validate_detection(detection):
    if not isinstance(detection, dict) or 'affine' not in detection or 'shape' not in detection:
        raise ValueError('Invalid nodule detection record')
    validate_candidates(detection, detection['affine'], detection['shape'])
    for row in detection['candidates']:
        if 'corners_lps_mm' not in row or row.get('review', 'pending') not in DECISIONS:
            raise ValueError('Invalid candidate review')


def validate_renal(report):
    lesions = report.get('lesions')
    if not isinstance(lesions, list) or len(lesions) > 4096:
        raise ValueError('Invalid renal cyst result')
    ids = set()
    for row in lesions:
        if (not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id']
                or row['id'] in ids or row.get('side') not in ('left', 'right')
                or type(row.get('number')) != int or row['number'] < 1
                or row.get('review', 'pending') not in DECISIONS):
            raise ValueError('Invalid renal cyst lesion')
        point = row.get('center_lps_mm')
        if (not isinstance(point, list) or len(point) != 3
                or not all(type(x) in (float, int) and isfinite(x) for x in point)):
            raise ValueError('Invalid renal cyst location')
        if 'volume_ml' in row:
            volume = row['volume_ml']
            if type(volume) not in (int, float) or not isfinite(volume) or volume <= 0:
                raise ValueError('Invalid renal cyst volume')
        ids.add(row['id'])


def validate_state(groups):
    if not isinstance(groups, dict) or len(groups) > 4096:
        raise ValueError('Invalid CT analysis workspace')
    for key, group in groups.items():
        if not isinstance(group, dict) or not set(group) <= {'nodules', 'radiomics', 'selectedCandidate', 'runs', 'selectedRuns', 'reviewTarget'}:
            raise ValueError('Invalid CT analysis group')
        reports = group.get('radiomics', {})
        if not isinstance(reports, dict) or len(reports) > 4096:
            raise ValueError('Invalid radiomics report list')
        for mask_id, report in reports.items():
            if (not isinstance(report, dict) or report.get('maskId') != mask_id
                    or not isinstance(report.get('features'), list) or not 1 <= len(report['features']) <= 4096
                    or not isinstance(report.get('source'), dict) or not isinstance(report.get('settings'), dict)
                    or not all(isinstance(report.get(k), str) for k in ('engine', 'version', 'simpleitk_version',
                        'numpy_version', 'preset', 'completed_at', 'limitations', 'maskName'))):
                raise ValueError('Invalid radiomics report')
            source = report['source']
            if (source.get('segmentation_id') != mask_id or source.get('series_uid') != report.get('series')
                    or source.get('source_fingerprint') != report.get('fingerprint')
                    or source.get('phase') != report.get('phase')
                    or not isinstance(source.get('mask_sha256'), str) or len(source['mask_sha256']) != 64
                    or not all(isinstance(source.get(k), list) and len(source[k]) == 3
                               and all(type(v) is int for v in source[k])
                               for k in ('mask_offset_kji', 'mask_shape_kji'))):
                raise ValueError('Invalid radiomics segmentation source')
            for row in report['features']:
                if (not isinstance(row, dict) or set(row) != {'name', 'unit', 'value'}
                        or not isinstance(row['name'], str) or not isinstance(row['unit'], str)
                        or type(row['value']) not in (float, int) or not isfinite(row['value'])):
                    raise ValueError('Invalid radiomics feature')
        results = list(reports.values())
        if 'nodules' in group:
            validate_detection(group['nodules'])
            results.append(group['nodules'])
        runs = group.get('runs', {})
        selection = group.get('selectedRuns', {})
        if (not isinstance(runs, dict) or not set(runs) <= set(TASK_IDS)
                or not isinstance(selection, dict) or not set(selection) <= set(TASK_IDS)):
            raise ValueError('Invalid analysis tasks')
        for task in TASK_IDS:
            history = runs.get(task, [])
            if not isinstance(history, list) or len(history) > 4096:
                raise ValueError('Invalid analysis run history')
            ids = {'legacy'} if task == 'nodules' and 'nodules' in group else set()
            for report in history:
                if (not isinstance(report, dict) or not isinstance(report.get('runId'), str)
                        or not report['runId'] or report['runId'] in ids
                        or not all(isinstance(report.get(k), str) and report[k]
                                   for k in ('batchId', 'model', 'version'))):
                    raise ValueError('Invalid analysis run')
                ids.add(report['runId'])
                if task == 'nodules':
                    validate_detection(report)
                else:
                    validate_renal(report)
                results.append(report)
            if task in selection and (not isinstance(selection[task], str) or selection[task] not in ids):
                raise ValueError('Unknown selected run')
        for task in TASK_IDS:
            for run in task_runs(group, task):
                index = run.get("lesionIndex", 0)
                if type(index) is not int or not 0 <= index < max(1, len(review_rows(run, task))):
                    raise ValueError("Invalid CT review position")
        if "reviewTarget" in group:
            target = group["reviewTarget"]
            if not isinstance(target, dict) or target.get("task") not in TASK_IDS:
                raise ValueError("Invalid CT review target")
            task = target["task"]
            run = next((r for r in task_runs(group, task) if r.get("runId", "legacy") == target.get("runId")), {})
            index = target.get("lesionIndex")
            if (type(index) is not int or not 0 <= index < len(review_rows(run, task))
                    or not isinstance(target.get("maskId"), str) or not target["maskId"]):
                raise ValueError("Invalid CT review target")
        if 'selectedCandidate' in group:
            index = group['selectedCandidate']
            if type(index) is not int or not 0 <= index < len(selected_run(group, 'nodules').get('candidates', [])):
                raise ValueError('Invalid selected candidate')
        for result in results:
            phase = result.get('phase')
            if (not isinstance(result.get('series'), str) or not isinstance(result.get('fingerprint'), str)
                    or not isinstance(result.get('completed'), str) or (phase is not None and type(phase) is not int)
                    or key != f"{result['series']}/{phase}/{result['fingerprint']}"):
                raise ValueError('Invalid CT analysis source')
