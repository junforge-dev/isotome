"""Independent synthetic source calibration, temporal ordering and exclusion cases."""
import numpy as np
import pytest
from pydicom import dcmread
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, EnhancedCTImageStorage, ExplicitVRLittleEndian, generate_uid

from isotome_core.ct import classic_ct_value_meta, ct_view_error
from isotome_core.dicom_loader import DicomLoader
from isotome_core.dicom_scanner import DicomFolderScanner
from isotome_core.volume_manager import VolumeManager, VolumeBuildError


def item(**attrs):
    d = Dataset()
    for key, value in attrs.items():
        setattr(d, key, value)
    return d


def image():
    d = item(Modality="CT", SOPClassUID=CTImageStorage, SOPInstanceUID=generate_uid(),
             Rows=2, Columns=3, SamplesPerPixel=1, PhotometricInterpretation="MONOCHROME2",
             BitsAllocated=16, BitsStored=16, HighBit=15, PixelRepresentation=1)
    d.file_meta = FileMetaDataset()
    d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    return d


@pytest.mark.parametrize("variant,missing", [
    ("absent", True), ("center", True), ("empty", True), ("width", True),
    ("pair", False), ("table", False), ("other_units", False), ("other_sop", False),
])
def test_scan_distinguishes_classic_hu_without_voi(tmp_path, variant, missing):
    from pydicom.uid import SecondaryCaptureImageStorage
    from isotome_core.dicom_scanner import _read_instance

    ds = image()
    ds.SeriesInstanceUID = generate_uid()
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.RescaleType = "US" if variant == "other_units" else "HU"
    if variant == "other_sop":
        ds.SOPClassUID = SecondaryCaptureImageStorage
    elif variant == "table":
        ds.VOILUTSequence = [item(LUTDescriptor=[2, 0, 16], LUTData=b"\0\0\xff\xff")]
    if variant in ("center", "pair", "empty"):
        ds.WindowCenter = 40
    if variant in ("width", "pair", "empty"):
        ds.WindowWidth = None if variant == "empty" else 400
    path = tmp_path / "slice.dcm"
    ds.PixelData = bytes(12)
    ds.save_as(path, enforce_file_format=True)
    for header in (ds, dcmread(path, stop_before_pixels=True)):
        raw_lut = header.get_item(0x00283010)
        record = _read_instance(path, header)
        assert record.ct_hu_without_voi is missing
        assert header.get_item(0x00283010) is raw_lut


@pytest.mark.parametrize("declaration,burned,identifiable", [
    (None, "", False), ("NO", "NO", False), (" YES", "YES", True),
    (["NO", "YES"], "YES", True), (["NO", "NO"], "", False),
])
def test_pixel_warnings_survive_the_clinical_image_scan(tmp_path, declaration, burned, identifiable):
    from isotome_core.dicom_scanner import _read_instance

    ds = image()
    ds.SeriesInstanceUID = generate_uid()
    if declaration is not None:
        ds.BurnedInAnnotation = ds.RecognizableVisualFeatures = declaration
    frame = _read_instance(tmp_path / "slice", ds)
    assert frame.image_facts is None
    assert frame.burned_in_annotation == burned
    assert frame.recognizable_visual_features is identifiable


def test_sparse_scan_does_not_query_missing_time_and_demographic_attributes(tmp_path, monkeypatch):
    """Most slices carry none of the optional timing keys. Avoid a miss for every key."""
    from isotome_core.dicom_scanner import _read_instance

    ds = image()
    ds.SeriesInstanceUID = generate_uid()
    ds.TemporalPositionIdentifier = 2
    ds.TriggerTime = "75.25"
    ds.AcquisitionTime = "091756.025"
    ds.StudyDate = "20261218"
    ds.PatientAge = "030Y"
    ds._voxplane_tube_current_ma = 73.5
    missing = []
    original = Dataset.__getattr__

    def probe(self, key):
        if self is ds and key in ("TemporalPositionIndex", "PhaseDescription", "PatientSex",
                                   "NominalPercentageOfCardiacPhase", "SeriesDate", "AcquisitionDate"):
            missing.append(key)
        return original(self, key)

    monkeypatch.setattr(Dataset, "__getattr__", probe)
    result = _read_instance(tmp_path / "slice.dcm", ds)
    assert result.phase_values == (("TemporalPositionIdentifier", 2),
                                   ("TriggerTime", 75.25), ("AcquisitionTime", "091756.025"))
    assert result.acquisition_datetime == "2026.12.18 09:17:56"
    assert (result.patient_age, result.patient_sex, result.tube_current_ma) == ("030Y", "", 73.5)
    assert not missing


@pytest.mark.parametrize("kind,unit,domain,read_hu", [
    (None, None, "legacy", False),
    ("AXIAL", None, "HU", True),
    ("AXIAL", "HU", "HU", True),
    ("LOCALIZER", "HU", "", True),
    ("AXIAL", "US", "", False),
    (None, "US", "US", False),
    (None, "MGML", "", False),
])
def test_scan_computes_value_domain_once(tmp_path, monkeypatch, kind, unit, domain, read_hu):
    from isotome_core import ct
    from isotome_core.dicom_scanner import _read_instance

    d = image()
    d.SeriesInstanceUID = generate_uid()
    d.RescaleSlope, d.RescaleIntercept = 1, -1024
    if unit:
        d.RescaleType = unit
    if kind:
        d.ImageType = ["ORIGINAL", "PRIMARY", kind]
    calls = 0

    def evaluate(dataset):
        nonlocal calls
        calls += 1
        return classic_ct_value_meta(dataset)

    monkeypatch.setattr(ct, "classic_ct_value_meta", evaluate)
    instance = _read_instance(tmp_path / "test", d)
    assert ct.volume_domain(instance) == domain
    assert instance.ct_hu_pixels is read_hu
    assert instance.ct_hu_supported is (domain == "HU")
    assert calls <= 1


def test_stored_bounds_padding_and_conflicting_functional_groups(tmp_path):
    d = image()
    d.SOPClassUID = EnhancedCTImageStorage
    d.NumberOfFrames = 1
    d.PixelPaddingValue = 2
    d.PixelData = np.array([0, 1, 2, 3, 4, 5], dtype="<i2").tobytes()
    transform = item(RescaleType="US", RescaleSlope=.1, RescaleIntercept=-1024)
    mapping = item(RealWorldValueFirstValueMapped=1, RealWorldValueLastValueMapped=4,
                   RealWorldValueSlope=2., RealWorldValueIntercept=0.,
                   MeasurementUnitsCodeSequence=[item(CodingSchemeDesignator="UCUM",
                                                      CodeValue="mg/mL", CodeMeaning="concentration")])
    d.SharedFunctionalGroupsSequence = [item(
        PixelMeasuresSequence=[item(PixelSpacing=[1, 1])],
        CTImageFrameTypeSequence=[item(FrameType=["DERIVED", "PRIMARY", "VOLUME", "NONE"],
                                       PixelPresentation="MONOCHROME")],
        PlaneOrientationSequence=[item(ImageOrientationPatient=[1, 0, 0, 0, 1, 0])],
        PixelValueTransformationSequence=[transform], RealWorldValueMappingSequence=[mapping])]
    frame = item(PlanePositionSequence=[item(ImagePositionPatient=[0, 0, 0])])
    d.PerFrameFunctionalGroupsSequence = [frame]
    path = tmp_path / "enhanced"
    d.save_as(path, enforce_file_format=True)
    loader = DicomLoader()
    header, pixels = loader.read_frame(path, 0)
    result = loader.load_dataset(header, None, False, modality_pixels=pixels)
    np.testing.assert_equal(result.modality_pixel, [[np.nan, 2, np.nan], [6, 8, np.nan]])
    assert result.pixel_value_meta.ct_unit_basis == "rwvm"
    assert loader.cache_bytes == pixels.nbytes + len(d.PixelData)
    frame.PixelValueTransformationSequence = [item(RescaleSlope=2)]
    d.save_as(path, enforce_file_format=True)
    with pytest.raises(ValueError):
        DicomLoader().read_frame(path, 0)


def make_cycle(root, *, same=False, count=3, unit="US", change=None, layers=(2, 0, 1)):
    study, reference, series = generate_uid(), generate_uid(), generate_uid()
    for t in range(count):
        if not same:
            series = generate_uid()
        for z in layers:
            d = image()
            d.PatientID = "SYNTHETIC"
            d.SeriesInstanceUID, d.StudyInstanceUID, d.FrameOfReferenceUID = series, study, reference
            d.ImageType = ["DERIVED", "SECONDARY"]
            d.SeriesDescription = "Dynamic" if same else f"Dynamic phase {t}"
            if same:
                d.TemporalPositionIdentifier = t + 1
                d.NumberOfTemporalPositions = count
            d.ImagePositionPatient = [0, 0, z * 2]
            d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            d.InstanceNumber, d.PixelSpacing = z + 1, [.7, .8]
            d.SliceThickness, d.SpacingBetweenSlices = 2, 2
            d.RescaleSlope, d.RescaleIntercept, d.RescaleType = 2, -33, unit
            d.WindowCenter, d.WindowWidth = 31, 55
            d.PixelData = np.full((2, 3), t * 10 + z, dtype="<i2").tobytes()
            if change and change(d, t, z):
                continue
            d.save_as(root / f"{t}-{z}", enforce_file_format=True)
    return list(DicomFolderScanner().scan_files(sorted(root.iterdir()), folder=root,
                                                can_publish=lambda: False))[-1].series


@pytest.mark.parametrize("unit", ["HU", "US"])
@pytest.mark.parametrize("center", [4, 5])
def test_ct_volume_uses_the_nearest_valid_window_in_physical_order(tmp_path, unit, center):
    def change(ds, t, z):
        ds.InstanceNumber = 9 - z
        if z == center:
            ds.WindowCenter, ds.WindowWidth, ds.VOILUTFunction = -24, 60, "SIGMOID"
        elif z < 3:
            ds.WindowCenter, ds.WindowWidth = -999, 1
        else:
            del ds.WindowWidth

    series, = make_cycle(tmp_path, count=1, unit=unit, change=change, layers=reversed(range(9)))
    volume = VolumeManager().get_or_build(series)
    assert (volume.default_window.center, volume.default_window.width) == (-24, 60)
    assert volume.representative_instance_meta.voi_lut_function == "SIGMOID"
    assert volume.representative_instance_meta.instance_number == 9 - center
    np.testing.assert_equal(volume.modality_pixels[:, 0, 0], 2 * np.arange(9) - 33)
    assert volume.pixel_value_meta.unit == ("HU" if unit == "HU" else "a.u.")


def test_spacing_tolerance_cannot_hide_a_duplicate_plane(tmp_path):
    from dataclasses import replace

    series, = make_cycle(tmp_path, count=1, unit="HU")
    duplicate = replace(series, instances=tuple(
        replace(instance, image_position_patient=(0., 0., z))
        for instance, z in zip(series.instances, (0., 0., .0008))))
    assert ct_view_error(duplicate, "mpr")


def test_grid_preserves_endpoints_with_rounded_oblique_positions(tmp_path):
    from dataclasses import replace

    series, = make_cycle(tmp_path, count=1, unit="HU")
    # A spacing of 5/12 mm steps by -0.25 and 1/3 mm in patient Y and Z.
    # DS rounding makes the more frequent adjacent step a biased estimate.
    source = series.instances[0]
    origin = np.array([-3., 4., -100.])
    positions = np.round(origin + np.outer(np.arange(301), (0., -.25, 1/3)), 3)

    def stack(points):
        return replace(series, instances=tuple(
            replace(source, instance_number=k + 1, sop_instance_uid=f"2.25.{k + 1}",
                    image_position_patient=tuple(pos),
                    image_orientation_patient=(1., 0., 0., 0., .8, .6))
            for k, pos in enumerate(points[::-1])))

    candidate = stack(positions)
    assert not ct_view_error(candidate, "mpr")
    plan = VolumeManager.plan_reconstruction(candidate)
    assert plan.geometry.slice_spacing == pytest.approx(5/12, abs=1e-12)
    indices = np.column_stack((np.arange(301), np.zeros((301, 2)), np.ones(301)))
    predicted = (indices @ plan.geometry.voxel_to_patient.T)[:, :3]
    np.testing.assert_allclose(predicted, positions, rtol=0, atol=.0005)
    np.testing.assert_allclose(predicted[[0, -1]], positions[[0, -1]], rtol=0, atol=1e-10)

    for axis in (0, 2):
        # Slowly varying input can pass every local gap check but curve away
        # from the patient grid between the two endpoints.
        bowed = positions.copy()
        bowed[:, axis] += .01 * np.sin(np.linspace(0., np.pi, len(positions)))
        assert ct_view_error(stack(bowed), "mpr")


@pytest.mark.parametrize("same,count,unit", [(True, 4, "US"), (False, 10, "US"), (False, 2, "HU")])
def test_temporal_domains_and_phase_pixels(tmp_path, same, count, unit):
    series = make_cycle(tmp_path, same=same, count=count, unit=unit)[0]
    assert series.supports_four_d and len(series.phases) == count
    assert not ct_view_error(series, "4d")
    assert bool(ct_view_error(series, "fusion")) == (unit != "HU")
    from isotome_core.pet_fusion import fusion_series_error
    if unit != "HU":
        assert fusion_series_error(series)
    manager = VolumeManager()
    for t, phase in enumerate(series.phases):
        v = manager.get_or_build(series, phase.phase_identifier)
        assert v.pixel_value_meta.unit == ("HU" if unit == "HU" else "a.u.")
        assert (v.default_window.center, v.default_window.width) == (31, 55)
        np.testing.assert_equal(v.modality_pixels[:, 0, 0], (10*t + np.arange(3))*2 - 33)


@pytest.mark.parametrize("problem", ["kernel", "unit", "count", "reference", "conflict",
                                      "gap", "slice", "acquisition", "irregular", "energy"])
def test_do_not_link_ambiguous_or_incomplete_cycles(tmp_path, problem):
    def change(d, t, z):
        if problem == "kernel" and t == 1:
            d.ConvolutionKernel = "BONE"
        if problem == "unit" and t == 1:
            d.RescaleType = "HU"
        if problem == "count":
            d.NumberOfTemporalPositions = 4
        if problem == "reference":
            del d.FrameOfReferenceUID
        if problem == "conflict":
            d.TemporalPositionIdentifier = 1
        if problem == "gap" and t == 2:
            d.SeriesDescription = "Dynamic phase 4"
        if problem == "acquisition":
            d.SeriesDescription, d.AcquisitionNumber = "Routine", t + 1
        if problem == "irregular" and z == 2:
            d.ImagePositionPatient = [0, 0, 7]
        if problem == "energy" and t == 0:
            d.KVP = 80
        return problem == "slice" and t == z == 1
    assert not any(s.phases for s in make_cycle(tmp_path, change=change))


def test_mixed_slices_and_missing_units(tmp_path):
    def change(d, t, z):
        if z == 0:
            d.RescaleType = "HU"
    s = make_cycle(tmp_path, count=1, change=change)[0]
    with pytest.raises(VolumeBuildError):
        VolumeManager().get_or_build(s)
    d = dcmread(s.first_file)
    del d.ImageType, d.RescaleType
    assert classic_ct_value_meta(d).ct_unit_basis == "missing"
    d.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    assert classic_ct_value_meta(d).ct_unit_basis == "standard"
    d.RescaleType = "US"
    assert classic_ct_value_meta(d).ct_unit_basis == "conflict"


@pytest.mark.parametrize("unit", ("HU", "US"))
@pytest.mark.parametrize("problem", ("kernel", "time", "partial-time", "projection", "energy", "sampled", "mixed-index"))
def test_invalid_static_stacks_keep_2d_without_joining_slices(tmp_path, problem, unit):
    def change(ds, t, z):
        if problem == "kernel":
            ds.ConvolutionKernel = "SOFT" if z == 1 else "BONE"
        if problem == "time":
            ds.TemporalPositionIdentifier = 1 + z % 2
        if problem == "partial-time" and z == 1:
            ds.TemporalPositionIdentifier = 2
        if problem == "projection":
            ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL", "MAX_IP"]
        if problem == "sampled":
            ds.VolumetricProperties = "SAMPLED"
        if problem == "energy":
            ds.KVP = 80 if z == 1 else 140
        if problem == "mixed-index":
            ds.TemporalPositionIndex = z + 1

    series = make_cycle(tmp_path, count=1, unit=unit, change=change)[0]
    assert not ct_view_error(series, "2d")
    assert not series.supports_four_d
    with pytest.raises(VolumeBuildError):
        VolumeManager().get_or_build(series)
    for view in ("mpr", "cpr", "3d", "comparempr", "fusion"):
        assert ct_view_error(series, view)


@pytest.mark.parametrize("problem", ("partial", "missing-series", "conflict", "zero-index", "empty-time",
                                     "creation-time", "acquisition-time", "acquisition-and-time"))
def test_do_not_lose_series_or_prove_a_cycle_with_timestamps(tmp_path, problem):
    def change(ds, t, z):
        if problem == "partial" and (t, z) != (1, 2):
            ds.TemporalPositionIdentifier = t + 1
        if problem == "missing-series" and t != 1:
            ds.TemporalPositionIdentifier = t + 1
        if problem == "conflict":
            ds.TemporalPositionIdentifier = 1
            ds.TemporalPositionIndex = t + 1
        if problem == "zero-index":
            ds.TemporalPositionIndex = t
        if problem == "empty-time":
            ds.TemporalPositionIdentifier = t + 1 if t != 1 else None
        if problem.endswith("-time") and problem != "empty-time":
            ds.SeriesDescription = "Routine"
            if problem == "creation-time":
                ds.ContentTime = f"0920{t:02d}"
            else:
                ds.AcquisitionTime = f"0920{t:02d}"
                if problem == "acquisition-and-time":
                    ds.AcquisitionNumber = t + 1

    series = make_cycle(tmp_path, count=3, change=change)
    assert len(series) == 3 and not any(s.phases or s.supports_four_d for s in series)
    assert not any(ct_view_error(s, "2d") for s in series)


@pytest.mark.parametrize("keyword", ("TriggerTime", "NominalPercentageOfRespiratoryPhase",
                                     "TemporalPositionTimeOffset", "TemporalPositionIndex"))
def test_same_series_temporal_markers_require_a_full_regular_grid(tmp_path, keyword):
    def change(ds, t, z):
        del ds.TemporalPositionIdentifier
        setattr(ds, keyword, t + 1 if keyword == "TemporalPositionIndex" else float(t * 20))

    series = make_cycle(tmp_path, same=True, change=change)[0]
    assert series.supports_four_d and series.phase_source_keyword == keyword
    assert ct_view_error(series, "mpr") and not ct_view_error(series, "4d")
    for t, phase in enumerate(series.phases):
        volume = VolumeManager().get_or_build(series, phase.phase_identifier)
        np.testing.assert_equal(volume.modality_pixels[:, 0, 0], (10*t + np.arange(3))*2 - 33)
    (tmp_path / "1-2").unlink()
    records = list(DicomFolderScanner().scan_files(sorted(tmp_path.iterdir()), folder=tmp_path,
                                                    can_publish=lambda: False))[-1].series
    assert not any(s.supports_four_d for s in records)


@pytest.mark.parametrize("keyword", ("ContentTime", "AcquisitionTime", "AcquisitionNumber"))
def test_declared_temporal_count_can_confirm_repeated_acquisitions(tmp_path, keyword):
    def change(ds, t, z):
        ds.SeriesDescription = "Routine"
        ds.NumberOfTemporalPositions = 3
        setattr(ds, keyword, t + 1 if keyword == "AcquisitionNumber" else f"0955{t:02d}")
    records = make_cycle(tmp_path, change=change)
    assert all(s.supports_four_d and s.phase_source_keyword == keyword for s in records)


def test_semantically_equal_numeric_parameters_do_not_split_a_cycle(tmp_path):
    def change(ds, t, z):
        ds.KVP = "120" if t else "120.00"
        ds.ReconstructionDiameter = "360." if z == 1 else "360"
        if z:
            ds.MultienergyCTAcquisition = "NO"

    series = make_cycle(tmp_path, change=change)
    assert all(r.supports_four_d for r in series)
    assert VolumeManager().get_or_build(series[0]).pixel_value_meta.unit == "a.u."


@pytest.mark.parametrize("mode", ("one", "alternating", "different-phases", "same-energy", "missing", "zero"))
def test_vmi_energy_is_not_a_time_or_spatial_coordinate(tmp_path, mode):
    def change(ds, t, z):
        ds.MultienergyCTAcquisition = "YES"
        ds.ImageType = ["DERIVED", "PRIMARY", "AXIAL", "VMI"]
        energy = 40 + (40*t if mode == "different-phases" else 40*(z % 2) if mode == "alternating" else 0)
        if mode != "missing":
            ds.MultienergyCTCharacteristicsSequence = [item(
                MonoenergeticEnergyEquivalent=float(energy if mode != "zero" else 0))]

    series = make_cycle(tmp_path, count=2 if mode in ("different-phases", "same-energy") else 1,
                        unit="HU", change=change)
    assert all(s.supports_four_d == (mode == "same-energy") for s in series)
    for r in series:
        assert not ct_view_error(r, "2d")
        if mode in ("alternating", "missing", "zero"):
            with pytest.raises(VolumeBuildError):
                VolumeManager().get_or_build(r)
        else:
            assert VolumeManager().get_or_build(r).pixel_value_meta.unit == "HU"


@pytest.mark.parametrize("mode", ("suffix-gap", "reversed-index", "item-gap", "respiratory", "cardiac", "malformed"))
def test_another_time_tag_cannot_hide_conflicting_evidence(tmp_path, mode):
    def change(ds, t, z):
        ds.TriggerTime = 50 * t
        if mode == "suffix-gap":
            ds.SeriesDescription = f"Dynamic ph{(0, 1, 4)[t]}"
        if mode == "reversed-index":
            ds.TemporalPositionIndex = t + 1
            ds.TemporalPositionIdentifier = 3 - t
        if mode == "item-gap":
            ds.NominalPercentageOfRespiratoryPhase = float(20*t) if t != 1 else None
        if mode == "respiratory":
            ds.NominalPercentageOfRespiratoryPhase = float(t * 80)
        if mode == "cardiac":
            ds.NominalPercentageOfCardiacPhase = float((t-1) * 20)
        if mode == "malformed":
            ds.SeriesDescription = "Dynamic ph" + ("0", "10%", "20%")[t]

    series = make_cycle(tmp_path, change=change)
    assert not any(r.supports_four_d for r in series)


@pytest.mark.parametrize("shift, allowed", [(0., True), (.0001, True), (.01, False)])
def test_ct_phase_coordinate_roundoff_has_an_absolute_limit(tmp_path, shift, allowed):
    def change(ds, t, z):
        ds.ImagePositionPatient = [0, shift if t else 0., z * 2]
    records = make_cycle(tmp_path, change=change)
    assert all(r.supports_four_d is allowed for r in records)


@pytest.mark.parametrize("count", [None, 2])
def test_per_slice_trigger_delay_is_not_implicitly_a_time_dimension(tmp_path, count):
    def change(ds, t, z):
        ds.TriggerTime = 100 + 50 * (z % 2)
        if count is not None:
            ds.NumberOfTemporalPositions = count

    series = make_cycle(tmp_path, count=1, unit="HU", change=change)[0]
    assert not series.supports_four_d
    assert not ct_view_error(series, "2d")
    assert bool(ct_view_error(series, "mpr")) == bool(count)
    if count:
        with pytest.raises(VolumeBuildError):
            VolumeManager.plan_reconstruction(series)
    else:
        VolumeManager.plan_reconstruction(series)


@pytest.mark.parametrize("case", ("linear", "missing", "precision", "ambiguous", "invalid", "hu"))
def test_classic_ct_measures_stored_rwvm_without_rewindowing_source(tmp_path, case):
    d = image()
    d.ImageType = ["DERIVED", "PRIMARY", "AXIAL"]
    d.MultienergyCTAcquisition = "YES"
    d.RescaleSlope, d.RescaleIntercept, d.RescaleType = 2., -3., "US"
    d.WindowCenter, d.WindowWidth = 1, 10
    d.PixelData = np.array([[-1, 0, 1], [2, 3, 4]], dtype="<i2").tobytes()
    d.PixelPaddingValue = -1
    if case == "missing":
        del d.RescaleSlope
    if case == "precision":
        d.RescaleIntercept = 1e9
    if case == "hu":
        d.RescaleType = "HU"
    reference = DicomLoader().load_dataset(d, None, False)
    mapping = item(RealWorldValueFirstValueMapped=0, RealWorldValueLastValueMapped=3,
                   RealWorldValueSlope=.25, RealWorldValueIntercept=-.125,
                   MeasurementUnitsCodeSequence=[item(CodeValue="mg/mL", CodingSchemeDesignator="UCUM",
                                                      CodeMeaning="milligrams per milliliter")])
    if case == "invalid":
        mapping.RealWorldValueLUTData = [4., 3., 2., 1.]
    d.RealWorldValueMappingSequence = [mapping] * (2 if case == "ambiguous" else 1)
    path = tmp_path / "material"
    d.save_as(path, enforce_file_format=True)
    loader = DicomLoader()
    header, pixels = loader.read_frame(path)
    frame = loader.load_dataset(header, None, False, modality_pixels=pixels)
    np.testing.assert_equal(frame.image, reference.image)
    if case == "hu":
        assert frame.pixel_value_meta.unit == "HU"
        np.testing.assert_equal(frame.modality_pixel, reference.modality_pixel)
    elif case in ("ambiguous", "invalid"):
        assert frame.pixel_value_meta.warning and frame.pixel_value_meta.unit == "a.u."
        np.testing.assert_equal(frame.modality_pixel, reference.modality_pixel)
    else:
        assert frame.pixel_value_meta.ct_unit_basis == "rwvm"
        assert frame.pixel_value_meta.unit == "mg/mL"
        np.testing.assert_equal(frame.window_pixels, reference.modality_pixel)
        np.testing.assert_equal(frame.modality_pixel, [[np.nan, -.125, .125], [.375, .625, np.nan]])


@pytest.mark.parametrize("defect", ["orientation", "spacing", "dimensions", "reference", "duplicate", "position", "single"])
def test_classic_view_preflight_agrees_with_grid_rejection(tmp_path, defect):
    def change(d, t, z):
        if defect == "single":
            return z > 0
        if z == 1:
            if defect == "orientation":
                d.ImageOrientationPatient = [0, 1, 0, -1, 0, 0]
            if defect == "spacing":
                d.PixelSpacing = [0.7, 1.]
            if defect == "dimensions":
                d.Rows, d.Columns = 3, 2
            if defect == "reference":
                d.FrameOfReferenceUID = generate_uid()
            if defect == "duplicate":
                d.ImagePositionPatient = [0, 0, 0]
            if defect == "position":
                d.ImagePositionPatient = [0, .2, 2]

    series = make_cycle(tmp_path, count=1, unit="HU", change=change)[0]
    assert not ct_view_error(series, "2d")
    with pytest.raises((ValueError, VolumeBuildError)):
        VolumeManager.plan_reconstruction(series)
    for view in ("mpr", "cpr", "3d", "comparempr", "fusion"):
        assert ct_view_error(series, view)


@pytest.mark.parametrize(("unit", "scheme", "token"), [
    ("a.u.", "UCUM", "[arb'U]"), ("mg/mL", "UCUM", "mg/ml"),
    ("mg/cm3", "UCUM", "mg/cm3"), ("ED", "UCUM", "10*23/ml"),
    ("EDW", "UCUM", "{ratio}"), ("Z_EFF", "DCM", "129320"),
    ("HU_MOD", "DCM", "129321"), ("ms", "UCUM", "ms"),
])
def test_measurement_sr_uses_standard_scalar_unit_codes(unit, scheme, token):
    from isotome_core.sr import _unit_code_sequence
    coded, = _unit_code_sequence(unit, coding_scheme="99TEST")
    assert (coded.CodingSchemeDesignator, coded.CodeValue) == (scheme, token)


@pytest.mark.parametrize("unit", ("10^-2MGML", "10^-3EDW", "10^-2 Z_EFF", "10^-1 PCT"))
def test_report_does_not_drop_unit_multiplier(unit):
    from isotome_core.pixel_calibration import report_unit_code
    assert report_unit_code(unit) is None
