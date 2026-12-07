"""Selectable lesion-analysis tasks and the pinned models they use."""

TASKS = (
    {
        "id": "nodules",
        "tool": "nodules",
        "titleId": "ai.task.nodules",
        "descriptionId": "ai.task.nodules.description",
        "model": "lung_nodule_ct_detection",
        "version": "9d6622fda0e52be0a4155fed2e0afb9c17bcd80b",
    },
    {
        "id": "renalCysts",
        "tool": "totalseg",
        "titleId": "ai.task.renalCysts",
        "descriptionId": "ai.task.renalCysts.description",
        "model": "Dataset297_TotalSegmentator_total_3mm_1559subj",
        "version": "2.18.0",
    },
)
