from __future__ import annotations

from io import BytesIO

import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from detector import MODEL_PATH, predict

st.set_page_config(page_title="RoadGuard AI", page_icon="🛣️", layout="wide")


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


st.title("🛣️ RoadGuard AI")
st.caption("نظام تعليمي لاكتشاف الحفر والشقوق في صور الطرق باستخدام الرؤية الحاسوبية")
with st.sidebar:
    st.header("الإعدادات")
    engine = st.selectbox("محرك الكشف", ["auto", "yolo", "opencv"],
                          format_func=lambda x: {"auto": "تلقائي", "yolo": "YOLOv8 مدرّب", "opencv": "OpenCV تجريبي"}[x])
    confidence = st.slider("حد الثقة (YOLO)", 0.05, 0.95,
                           0.10 if MODEL_PATH.exists() else 0.25, 0.05)
    if MODEL_PATH.exists():
        st.success("نموذج YOLO مدرّب متاح — هذه نسخة أولية راجع نتائجها")
    else:
        st.info("لم تُضف أوزاناً مدرّبة؛ التلقائي يستخدم وضع OpenCV التجريبي.")

uploaded = st.file_uploader("ارفع صورة طريق", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    try:
        image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
        if image.width * image.height > 25_000_000:
            st.error("الصورة كبيرة جداً. الحد الأقصى 25 ميغابكسل.")
            st.stop()
        with st.spinner("جاري تحليل الصورة..."):
            result = predict(image, engine=engine, confidence=confidence)
        left, right = st.columns(2)
        left.subheader("الصورة الأصلية")
        left.image(image, use_container_width=True)
        right.subheader("نتيجة الكشف")
        right.image(annotate(image, result["detections"]), use_container_width=True)
        a, b, c = st.columns(3)
        a.metric("إجمالي المناطق", len(result["detections"]))
        b.metric("حفر", result["summary"].get("pothole", 0))
        c.metric("شقوق", result["summary"].get("crack", 0))
        st.caption(f"المحرك: {result['engine']}")
        if result["warning"]:
            st.warning(result["warning"])
        with st.expander("تفاصيل الكشف (JSON)"):
            st.json(result)
        download_image = BytesIO()
        annotate(image, result["detections"]).save(download_image, format="PNG")
        st.download_button("تنزيل الصورة المعلمة", data=download_image.getvalue(),
                           file_name="roadguard_result.png", mime="image/png")
    except Exception as exc:
        st.error(f"تعذر تحليل الصورة: {exc}")
else:
    st.info("ارفع صورة واضحة للطريق لبدء التحليل.")

st.divider()
st.caption("نموذج أولي أكاديمي. يجب مراجعة النتائج بشرياً ولا يصلح لاتخاذ قرارات سلامة الطرق.")
