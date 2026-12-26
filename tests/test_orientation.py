# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from typing import Tuple

import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle

from docling.utils.orientation import (
    ocr_box_to_bounding_rectangle,
    rotate_bounding_box,
    rotate_bounding_rectangle,
)

IM_SIZE = (4, 5)
BBOX = BoundingBox(l=1, t=3, r=3, b=4, coord_origin=CoordOrigin.TOPLEFT)
RECT = BoundingRectangle(
    r_x0=1,
    r_y0=4,
    r_x1=3,
    r_y1=4,
    r_x2=3,
    r_y2=3,
    r_x3=1,
    r_y3=3,
    coord_origin=CoordOrigin.TOPLEFT,
)
RECT_90 = BoundingRectangle(
    r_x0=4,
    r_y0=3,
    r_x1=4,
    r_y1=1,
    r_x2=3,
    r_y2=1,
    r_x3=3,
    r_y3=3,
    coord_origin=CoordOrigin.TOPLEFT,
)
RECT_180 = BoundingRectangle(
    r_x0=3,
    r_y0=1,
    r_x1=1,
    r_y1=1,
    r_x2=1,
    r_y2=2,
    r_x3=3,
    r_y3=2,
    coord_origin=CoordOrigin.TOPLEFT,
)
RECT_270 = BoundingRectangle(
    r_x0=1,
    r_y0=1,
    r_x1=1,
    r_y1=3,
    r_x2=2,
    r_y2=3,
    r_x3=2,
    r_y3=1,
    coord_origin=CoordOrigin.TOPLEFT,
)


@pytest.mark.parametrize(
    ["bbox", "im_size", "angle", "expected_rectangle"],
    [
        # (BBOX, IM_SIZE, 0, RECT),
        # (BBOX, IM_SIZE, 90, RECT_90),
        (BBOX, IM_SIZE, 180, RECT_180),
        # (BBOX, IM_SIZE, 270, RECT_270),
        # (BBOX, IM_SIZE, 360, RECT),
        # (BBOX, IM_SIZE, -90, RECT_270),
        (BBOX, IM_SIZE, -180, RECT_180),
        # (BBOX, IM_SIZE, -270, RECT_90),
    ],
)
def test_rotate_bounding_box(
    bbox: BoundingBox,
    im_size: Tuple[int, int],
    angle: int,
    expected_rectangle: BoundingRectangle,
):
    rotated = rotate_bounding_box(bbox, angle, im_size)

    assert rotated == expected_rectangle
    expected_angle_360 = angle % 360
    assert rotated.angle_360 == expected_angle_360


# Slanted ~21° climbing rectangle in TOPLEFT coordinates (width ≈ 42.72, height ≈ 17.09).
SLANTED_IM_SIZE = (100, 200)
SLANTED_RECT = BoundingRectangle(
    r_x0=26.0,
    r_y0=56.0,
    r_x1=66.0,
    r_y1=41.0,
    r_x2=60.0,
    r_y2=25.0,
    r_x3=20.0,
    r_y3=40.0,
    coord_origin=CoordOrigin.TOPLEFT,
)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (
            0,
            SLANTED_RECT,
        ),
        (
            90,
            BoundingRectangle(
                r_x0=56.0,
                r_y0=74.0,
                r_x1=41.0,
                r_y1=34.0,
                r_x2=25.0,
                r_y2=40.0,
                r_x3=40.0,
                r_y3=80.0,
                coord_origin=CoordOrigin.TOPLEFT,
            ),
        ),
        (
            180,
            BoundingRectangle(
                r_x0=74.0,
                r_y0=144.0,
                r_x1=34.0,
                r_y1=159.0,
                r_x2=40.0,
                r_y2=175.0,
                r_x3=80.0,
                r_y3=160.0,
                coord_origin=CoordOrigin.TOPLEFT,
            ),
        ),
        (
            270,
            BoundingRectangle(
                r_x0=144.0,
                r_y0=26.0,
                r_x1=159.0,
                r_y1=66.0,
                r_x2=175.0,
                r_y2=60.0,
                r_x3=160.0,
                r_y3=20.0,
                coord_origin=CoordOrigin.TOPLEFT,
            ),
        ),
        (
            360,
            SLANTED_RECT,
        ),
        (
            -90,
            BoundingRectangle(
                r_x0=144.0,
                r_y0=26.0,
                r_x1=159.0,
                r_y1=66.0,
                r_x2=175.0,
                r_y2=60.0,
                r_x3=160.0,
                r_y3=20.0,
                coord_origin=CoordOrigin.TOPLEFT,
            ),
        ),
    ],
)
def test_rotate_bounding_rectangle_preserves_slant(
    angle: int, expected: BoundingRectangle
) -> None:
    rotated = rotate_bounding_rectangle(SLANTED_RECT, angle, SLANTED_IM_SIZE)

    assert rotated == expected
    assert rotated.angle_360 == (SLANTED_RECT.angle_360 + angle) % 360
    assert rotated.width == pytest.approx(SLANTED_RECT.width)
    assert rotated.height == pytest.approx(SLANTED_RECT.height)


def test_rotate_bounding_rectangle_edge_cases() -> None:
    # angle=0 must return a distinct copy rather than aliasing the input
    copied = rotate_bounding_rectangle(SLANTED_RECT, 0, SLANTED_IM_SIZE)
    assert copied is not SLANTED_RECT
    assert copied == SLANTED_RECT

    # BOTTOMLEFT inputs convert to TOPLEFT cleanly before rotation
    bottom_left_rect = SLANTED_RECT.to_bottom_left_origin(SLANTED_IM_SIZE[1])
    rotated = rotate_bounding_rectangle(bottom_left_rect, 90, SLANTED_IM_SIZE)
    assert rotated == rotate_bounding_rectangle(SLANTED_RECT, 90, SLANTED_IM_SIZE)

    with pytest.raises(ValueError, match="invalid orientation"):
        rotate_bounding_rectangle(SLANTED_RECT, 45, SLANTED_IM_SIZE)


@pytest.mark.parametrize("orientation", [0, 90, 180, 270])
def test_ocr_box_to_bounding_rectangle_preserves_oriented_rect(
    orientation: int,
) -> None:
    scale = 2.0
    offset = BoundingBox(
        l=10.0, t=20.0, r=60.0, b=120.0, coord_origin=CoordOrigin.TOPLEFT
    )

    mapped = ocr_box_to_bounding_rectangle(
        SLANTED_RECT,
        original_offset=offset,
        scale=scale,
        orientation=orientation,
        im_size=SLANTED_IM_SIZE,
    )
    expected = rotate_bounding_rectangle(SLANTED_RECT, orientation, SLANTED_IM_SIZE)

    assert mapped.coord_origin == CoordOrigin.TOPLEFT
    assert mapped.angle_360 == (SLANTED_RECT.angle_360 + orientation) % 360
    assert mapped.width == pytest.approx(SLANTED_RECT.width / scale)
    assert mapped.height == pytest.approx(SLANTED_RECT.height / scale)
    assert mapped.r_x0 == pytest.approx(expected.r_x0 / scale + offset.l)
    assert mapped.r_y0 == pytest.approx(expected.r_y0 / scale + offset.t)
    assert mapped.r_x2 == pytest.approx(expected.r_x2 / scale + offset.l)
    assert mapped.r_y2 == pytest.approx(expected.r_y2 / scale + offset.t)
