from __future__ import annotations

from PIL import Image, ImageDraw


def annotate(image: Image.Image, detections: list[dict]) -> Image.Image:
    out = image.convert("RGB").copy()
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    colors = {
        "pothole": (239, 68, 68),
        "longitudinal_crack": (245, 158, 11),
        "transverse_crack": (250, 204, 21),
        "alligator_crack": (168, 85, 247),
        "crack": (34, 197, 94),
    }
    display_names = {
        "longitudinal_crack": "longitudinal crack",
        "transverse_crack": "transverse crack",
        "alligator_crack": "alligator cracking",
    }
    for item in detections:
        x1, y1, x2, y2 = item["bbox"]
        color = colors.get(item["label"], (34, 197, 94))
        polygon = item.get("segmentation")
        if polygon and len(polygon) >= 3:
            overlay_draw.polygon([tuple(point) for point in polygon], fill=(*color, 72),
                                 outline=(*color, 230), width=max(2, out.width // 500))
    out = Image.alpha_composite(out.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(out)
    for item in detections:
        x1, y1, x2, y2 = item["bbox"]
        color = colors.get(item["label"], (34, 197, 94))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(3, out.width // 300))
        caption = f'{display_names.get(item["label"], item["label"])} {item["confidence"]:.0%}'
        draw.text((x1 + 3, max(0, y1 - 22)), caption, fill="white",
                  stroke_width=2, stroke_fill=color)
    return out
