import pytest
from vision.ball_quality import horizontal_box_visible


def test_interior_horizontal_box_is_visible():
    assert horizontal_box_visible(1920, [690, 373, 698, 380])
    assert horizontal_box_visible(1920, [1.01, 10, 1918.99, 20])


@pytest.mark.parametrize('bbox',[
    [0, 10, 10, 20], [1, 10, 10, 20], [-2, 10, 10, 20],
    [1890, 10, 1919, 20], [1890, 10, 1920, 20], [1890, 10, 1921, 20],
    [1889.998, 664.819, 1919.742, 698.513],
])
def test_boxes_touching_or_near_horizontal_boundaries_abstain(bbox):
    assert not horizontal_box_visible(1920, bbox)


def test_vertical_bounds_are_not_used_for_airborne_ball_rejection():
    assert horizontal_box_visible(1920, [626, 0, 643, 15])
    assert horizontal_box_visible(1920, [626, 1065, 643, 1080])
    assert horizontal_box_visible(1920, [626, -2, 643, 15])
    assert horizontal_box_visible(1920, [626, 1070, 643, 1082])


@pytest.mark.parametrize('bbox',[
    None, [], [1, 2, 3], [1, 2, 3, 4, 5], '1234',
    [20, 20, 20, 30], [20, 20, 10, 30], [20, 20, 30, 20],
    [20, 30, 30, 20], [float('nan'), 1, 30, 20],
    [20, 1, float('inf'), 20], [20, float('-inf'), 30, 20],
])
def test_malformed_or_invalid_geometry_abstains(bbox):
    assert not horizontal_box_visible(1920, bbox)


@pytest.mark.parametrize('width,margin',[
    (0, 1), (-1, 1), (float('nan'), 1), (float('inf'), 1),
    (1920, -1), (1920, float('nan')), (1920, float('inf')),
])
def test_invalid_image_width_or_margin_abstains(width, margin):
    assert not horizontal_box_visible(width, [20, 1, 30, 20], margin)


def test_margin_is_explicit_and_boundary_equality_still_abstains():
    assert horizontal_box_visible(100, [5, 0, 95, 10], margin=4)
    assert not horizontal_box_visible(100, [5, 0, 95, 10], margin=5)
    assert horizontal_box_visible(100, [.1, 0, 99.9, 10], margin=0)
    assert not horizontal_box_visible(100, [0, 0, 99.9, 10], margin=0)
