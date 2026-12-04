"""Conservative geometry checks for measured ball boxes."""
import math


def horizontal_box_visible(image_width, bbox, margin=1.0):
    """Require a complete horizontal box inside the image, away from its sides.

    A side-truncated ball cannot be distinguished reliably from a cropped
    distractor, so both cause abstention. This is not evidence of ball absence.
    Vertical image boundaries are deliberately not checked: an airborne ball
    may touch the top or bottom and still provide a usable measured box.
    """
    if isinstance(bbox, (str, bytes)):
        return False
    try:
        width, inset = float(image_width), float(margin)
        values = tuple(float(value) for value in bbox)
    except (TypeError, ValueError, OverflowError):
        return False
    if len(values) != 4 or not all(math.isfinite(value) for value in (width, inset, *values)):
        return False
    if width <= 0 or inset < 0:
        return False
    left, top, right, bottom = values
    if right <= left or bottom <= top:
        return False
    return left > inset and right < width - inset
