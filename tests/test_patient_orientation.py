import pytest

from isotome_core.patient_orientation import ImageEdgeDirectionLabels, displayed_image_edge_labels


@pytest.mark.parametrize("axes", [
    (1, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 1, 0),
    (1, 0, 0, 1, 0, 0),
    (1, 0, 0, -1, 0, 0),
    (1, 0, 0, .5, .866025, 0),
    (1, 0, 0, 0, 2, 0),
    (float("inf"), 0, 0, 0, 1, 0),
    (1, 0, 0, 0, float("nan"), 0),
])
def test_invalid_image_axes_never_label_any_edge(axes):
    assert displayed_image_edge_labels(axes) == ImageEdgeDirectionLabels()
    assert displayed_image_edge_labels(
        axes, rotation_degrees=25, horizontal_flip=True,
    ) == ImageEdgeDirectionLabels()


def test_rounded_oblique_axis_keeps_labels_after_rotation():
    labels = displayed_image_edge_labels((.7071, .7071, 0, 0, 0, -1), rotation_degrees=90)
    assert labels == ImageEdgeDirectionLabels("RA", "H", "LP", "F")
