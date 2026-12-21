"""Merge immutable import snapshots before publishing them on the GUI thread."""
from dataclasses import replace

from isotome_core.ct import legacy_classic_ct_uid
from isotome_core.dicom_scanner import _build_series_from_map, _build_series_record, is_legacy_capture_stack
from isotome_core.mr import mr_capture_uid, mr_group_key
from isotome_core.source_identity import SourceFrameIndex, require_unique_series_studies


def _phase_sources(phase):
    identities = set()
    for instance in phase.instances:
        prefix = (instance.study_instance_uid, instance.series_instance_uid)
        identities.add((*prefix, *instance.frame_identity))
        # Discovering a UID collision adds a digest to the original frame's
        # identity. Its same file still establishes continuity for open tabs.
        identities.add((*prefix, instance.sop_instance_uid, instance.path, instance.frame_index))
    return frozenset(identities)


def preserve_phase_identifiers(series, previous_phases):
    """Keep source identity stable while retaining the scanner's temporal order.

    IDs are opaque references used by open tabs, measurements and volume caches;
    their numeric order must not be used as the playback order. Existing source
    frames establish continuity even when another batch extends a phase stack.
    """
    if not series.phases or not previous_phases:
        return series
    previous = [(p.phase_identifier, _phase_sources(p)) for p in previous_phases]
    reserved = {identifier for identifier, _ in previous}
    assigned, phases = set(), []
    for phase in series.phases:
        sources = _phase_sources(phase)
        matches = {identifier for identifier, old_sources in previous if sources & old_sources}
        if len(matches) > 1:
            raise ValueError("Conflicting temporal source identities")
        if matches:
            identifier = matches.pop()
            if identifier in assigned:
                raise ValueError("Duplicate temporal source identity")
        else:
            identifier = phase.phase_identifier
            if identifier in reserved or identifier in assigned:
                identifier = max(reserved | assigned | {0}) + 1
        assigned.add(identifier)
        phases.append(replace(phase, phase_identifier=identifier))
    return replace(series, phases=tuple(phases))


def _preserve_series_phase_identifiers(rebuilt, previous_series):
    # Each previously published series keeps its own established mapping. New
    # peers inherit a matching existing group so adding an earlier timestamp
    # cannot silently redirect an open tab or historical ROI to another source.
    prior_groups = {}
    for series in previous_series.values():
        if series.phases:
            signature = tuple((p.phase_identifier, _phase_sources(p)) for p in series.phases)
            prior_groups[signature] = series.phases
    stable = []
    for series in rebuilt:
        prior = previous_series.get(series.series_instance_uid)
        phases = prior.phases if prior is not None else ()
        if not phases and series.phases and prior_groups:
            sources = frozenset().union(*(_phase_sources(p) for p in series.phases))
            matching = [(len(sources & frozenset().union(*(s for _, s in signature))), group)
                        for signature, group in prior_groups.items()]
            overlap, phases = max(matching, key=lambda item: item[0])
            if not overlap:
                phases = ()
        stable.append(preserve_phase_identifiers(series, phases))
    return stable


def _restore_display_ids(rebuilt, affected, incoming):
    """Keep old workspace tabs attached to their original source frames."""
    aliases, mr_groups = {}, {}
    for previous in affected:
        if not previous.instances:
            continue
        uid = previous.series_instance_uid
        source = previous.instances[0].series_instance_uid
        if uid != source:
            if uid == legacy_classic_ct_uid(previous) or uid == mr_capture_uid(previous):
                aliases[source] = uid
        elif previous.modality.upper() == "MR" and not any(i.image_facts for i in previous.instances):
            mr_groups[source] = {mr_group_key(i) for i in previous.instances}
    if not aliases and not mr_groups:
        return rebuilt, incoming

    # Older MR tabs used the source UID before echoes had their own display
    # IDs. Extend only the echo groups already in that tab. A later capture
    # needs a different ID even though it has the same source Series UID.
    stacks, result = {}, []
    for record in rebuilt:
        uid = record.series_instance_uid
        first = record.instances[0]
        source = first.series_instance_uid
        if source in mr_groups:
            capture = mr_capture_uid(record)
            if capture:
                aliases[uid] = capture
            elif mr_group_key(first) in mr_groups[source]:
                aliases[uid] = source
                stacks.setdefault(source, []).extend(record.instances)
                continue
        result.append(replace(record, series_instance_uid=aliases[uid]) if uid in aliases else record)
    result.extend(_build_series_record(items) for items in stacks.values())
    return result, {aliases.get(uid, uid) for uid in incoming}


def merge_import_snapshot(result, base_series, *, phase_reference_series=None):
    incoming_uids = {s.series_instance_uid for s in result.series}
    incoming_studies = {s.study_instance_uid for s in result.series}
    # Check before filtering to affected studies. Enhanced CT/MR can have
    # derived display UIDs, so compare the original series UIDs as well.
    if base_series:
        combined = (*base_series.values(), *result.series)
        require_unique_series_studies((s.study_instance_uid, s.series_instance_uid) for s in combined)
        require_unique_series_studies(
            (group.instances[0].study_instance_uid, group.instances[0].series_instance_uid)
            for s in combined for group in (s, *s.phases) if group.instances)
    # Progressive local previews can already have exposed new IDs to open tabs.
    # Their identity history is separate from the pre-import duplicate baseline.
    reference = base_series if phase_reference_series is None else phase_reference_series
    reference = {uid: series for uid, series in reference.items()
                 if series.study_instance_uid in incoming_studies}
    affected = [series for series in base_series.values()
                if series.study_instance_uid in incoming_studies]
    if not affected:
        return replace(result, series=_preserve_series_phase_identifiers(result.series, reference),
                       incoming_series_uids=frozenset(incoming_uids))
    sources = SourceFrameIndex()
    # Reconsider the affected studies so newly imported phase peers can link
    # across batches, using the scanner's same geometry/temporal checks.
    # A restored catalog may contain only one member of a temporal group;
    # include its linked sources too so all members share refreshed paths.
    for series in affected:
        for group in (series, *series.phases):
            for instance in group.instances:
                sources.add(instance)
    existing_files, new_files = set(), set()
    for series in result.series:
        for instance in series.instances:
            files = new_files if sources.add(instance, refresh=True) else existing_files
            files.add(instance.path)
    # An enhanced object is an existing file only if every incoming frame existed.
    # Restored 2D stacks must not lose frames or silently become quantitative
    # when the user adds another object to the same source series.
    legacy = {s.series_instance_uid for s in affected
              if s.instances and s.instances[0].series_instance_uid == s.series_instance_uid
              and is_legacy_capture_stack(s.instances)}
    if legacy:
        incoming_uids = {s.instances[0].series_instance_uid
                         if s.instances and s.instances[0].series_instance_uid in legacy
                         else s.series_instance_uid for s in result.series}
    rebuilt = _build_series_from_map(sources.series_map(), legacy_capture_uids=legacy,
        saved_ct_phases=(s.phases for s in affected if s.modality.upper() == "CT" and s.phases))
    rebuilt, incoming_uids = _restore_display_ids(rebuilt, affected, incoming_uids)
    stable = _preserve_series_phase_identifiers(rebuilt, reference)
    return replace(result, series=[series for series in stable
        if series.series_instance_uid in incoming_uids
        or series != base_series.get(series.series_instance_uid)],
        existing_file_count=len(existing_files - new_files),
        incoming_series_uids=frozenset(incoming_uids))
