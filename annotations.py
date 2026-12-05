from functools import lru_cache
from pathlib import Path

import matplotlib
from PIL import ImageDraw, ImageFont
from ultralytics.utils.plotting import colors

from nutrition import FOOD_NAMES


CLASS_COLORS = {name: colors(index) for index, name in enumerate(FOOD_NAMES)}
FONT_PATH = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"


@lru_cache(maxsize=24)
def label_font(size):
    return ImageFont.truetype(str(FONT_PATH), size)


def render_detections(image, detections):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    stroke = max(2, round((width + height) / 550))
    font_size = max(11, 5 * stroke)
    padding = stroke + 1

    for detection in detections:
        name = detection["class_name"]
        track_id = detection.get("track_id")
        label = f"{FOOD_NAMES.get(name, name)} {detection['confidence']:.0%}"
        if track_id is not None:
            label = f"#{track_id} {label}"
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        color = CLASS_COLORS.get(name, (92, 102, 118))
        font = label_font(font_size)
        text_width = draw.textlength(label, font=font)
        if text_width + 2 * padding > width:
            font = label_font(max(1, int(font_size * max(1, width - 2 * padding) / text_width)))
            text_width = draw.textlength(label, font=font)
        _, top, _, bottom = draw.textbbox((0, 0), label, font=font)
        label_width = text_width + 2 * padding
        label_height = bottom - top + 2 * padding
        left = min(max(0, x1), max(0, width - label_width))
        upper = max(0, y1 - label_height)
        red, green, blue = color
        text_color = "black" if (299 * red + 587 * green + 114 * blue) > 155000 else "white"

        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
        draw.rectangle((left, upper, left + label_width, upper + label_height), fill=color)
        draw.text((left + padding, upper + padding - top), label, fill=text_color, font=font)

    return annotated
