# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from typing import Optional, Tuple

from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle

CLIPPED_ORIENTATIONS = [0, 90, 180, 270]


def rotate_bounding_rectangle(
    rect: BoundingRectangle, angle: int, im_size: tuple[int, int]
) -> BoundingRectangle:
    """Rotate a bounding rectangle by a quarter-turn multiple in TOPLEFT coordinates.

    Maps coordinates from an image rotated by ``-angle`` degrees back onto an
    image of size ``im_size = (width, height)``.
    """
    rect = rect.to_top_left_origin(im_size[1])
    im_w, im_h = im_size
    angle = angle % 360
    if angle == 0:
        return rect.model_copy()

    corners = (
        (rect.r_x0, rect.r_y0),
        (rect.r_x1, rect.r_y1),
        (rect.r_x2, rect.r_y2),
        (rect.r_x3, rect.r_y3),
    )
    if angle == 90:
        rotated = [(y, im_w - x) for x, y in corners]
    elif angle == 180:
        rotated = [(im_w - x, im_h - y) for x, y in corners]
    elif angle == 270:
        rotated = [(im_h - y, x) for x, y in corners]
    else:
        msg = (
            f"invalid orientation {angle}, expected values in:"
            f" {sorted(CLIPPED_ORIENTATIONS)}"
        )
        raise ValueError(msg)

    return BoundingRectangle(
        r_x0=rotated[0][0],
        r_y0=rotated[0][1],
        r_x1=rotated[1][0],
        r_y1=rotated[1][1],
        r_x2=rotated[2][0],
        r_y2=rotated[2][1],
        r_x3=rotated[3][0],
        r_y3=rotated[3][1],
        coord_origin=CoordOrigin.TOPLEFT,
    )


def rotate_bounding_box(
    bbox: BoundingBox, angle: int, im_size: Tuple[int, int]
) -> BoundingRectangle:
    # The box is left top width height in TOPLEFT coordinates
    # Bounding rectangle start with r_0 at the bottom left whatever the
    # coordinate system. Then other corners are found rotating counterclockwise
    bbox = bbox.to_top_left_origin(im_size[1])
    return rotate_bounding_rectangle(
        BoundingRectangle.from_bounding_box(bbox), angle=angle, im_size=im_size
    )


def ocr_box_to_bounding_rectangle(
    bbox: BoundingBox | BoundingRectangle,
    *,
    original_offset: Optional[BoundingBox] = None,
    scale: float,
    orientation: int,
    im_size: Tuple[int, int],
) -> BoundingRectangle:
    # Map a detected box or oriented rectangle back to unscaled page coordinates
    if isinstance(bbox, BoundingRectangle):
        rect = rotate_bounding_rectangle(bbox, angle=orientation, im_size=im_size)
    else:
        rect = rotate_bounding_box(bbox, angle=orientation, im_size=im_size)
    rect = BoundingRectangle(
        r_x0=rect.r_x0 / scale,
        r_y0=rect.r_y0 / scale,
        r_x1=rect.r_x1 / scale,
        r_y1=rect.r_y1 / scale,
        r_x2=rect.r_x2 / scale,
        r_y2=rect.r_y2 / scale,
        r_x3=rect.r_x3 / scale,
        r_y3=rect.r_y3 / scale,
        coord_origin=CoordOrigin.TOPLEFT,
    )
    if original_offset is not None:
        if original_offset.coord_origin is not CoordOrigin.TOPLEFT:
            msg = f"expected coordinate origin to be {CoordOrigin.TOPLEFT.value}"
            raise ValueError(msg)
        rect.r_x0 += original_offset.l
        rect.r_x1 += original_offset.l
        rect.r_x2 += original_offset.l
        rect.r_x3 += original_offset.l
        rect.r_y0 += original_offset.t
        rect.r_y1 += original_offset.t
        rect.r_y2 += original_offset.t
        rect.r_y3 += original_offset.t
    return rect
