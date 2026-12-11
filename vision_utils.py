from __future__ import annotations

from PIL import Image, ImageDraw


def annotate(image: Image.Image, detections: list[dict]) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    colors = {"pothole": (239, 68, 68), "crack": (245, 158, 11)}
    for item in detections:
        x1, y1, x2, y2 = item["bbox"]
        color = colors.get(item["label"], (34, 197, 94))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(3, out.width // 300))
        caption = f'{item["label"]} {item["confidence"]:.0%}'
        draw.text((x1 + 3, max(0, y1 - 22)), caption, fill="white",
                  stroke_width=2, stroke_fill=color)
    return out
