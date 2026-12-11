from __future__ import annotations

import base64
from functools import partial
from hashlib import sha256
from io import BytesIO

import streamlit as st
from PIL import Image

from detector import MODEL_PATH, predict
from video_support import live_frame_callback, process_video
from vision_utils import annotate

st.set_page_config(page_title="RoadGuard AI", page_icon="🛣️", layout="wide")

st.title("🛣️ RoadGuard AI")
st.caption("نظام تعليمي لاكتشاف الحفر والشقوق في صور وفيديوهات الطرق")

with st.sidebar:
    st.header("الإعدادات")
    engine = st.selectbox(
        "محرك الكشف", ["auto", "yolo", "opencv"],
        format_func=lambda x: {"auto": "تلقائي", "yolo": "YOLOv8 مدرّب", "opencv": "OpenCV تجريبي"}[x],
    )
    confidence = st.slider(
        "حد الثقة (YOLO)", 0.10, 0.95, 0.35 if MODEL_PATH.exists() else 0.45, 0.05,
        help="رفع الحد يقلل الإنذارات الكاذبة عادةً، لكنه قد يفوّت أضراراً واضحة بصعوبة.",
    )
    if MODEL_PATH.exists():
        st.success("نموذج YOLO مدرّب متاح — هذه نسخة أولية راجع نتائجها")
    else:
        st.info("لم تُضف أوزاناً مدرّبة؛ التلقائي يستخدم وضع OpenCV التجريبي.")

mode = st.radio("طريقة التحليل", ["صورة", "فيديو مسجل", "كاميرا مباشرة"], horizontal=True)

if mode == "صورة":
    uploaded = st.file_uploader("ارفع صورة طريق", type=["jpg", "jpeg", "png", "webp"], key="image-upload")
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

elif mode == "فيديو مسجل":
    uploaded_video = st.file_uploader(
        "ارفع فيديو طريق", type=["mp4", "mov", "avi", "mkv", "webm"], key="video-upload"
    )
    if uploaded_video:
        video_bytes = uploaded_video.getvalue()
        video_key = sha256(video_bytes).hexdigest()
        st.video(video_bytes)
        options_left, options_right = st.columns(2)
        with options_left:
            sample_fps = st.select_slider("عدد الإطارات التي سنحللها في الثانية",
                                          options=[1, 2, 3], value=2)
        with options_right:
            max_seconds = st.select_slider("مدة التحليل من بداية الفيديو (ثانية)",
                                           options=[10, 20, 30, 60, 120], value=20)
        show_original = st.checkbox("عرض الفيديو الأصلي", value=False)
        if show_original:
            st.video(video_bytes)
        st.caption("الناتج GIF صامت. لتحليل أسرع اترك معدل العينة على 1–2 إطار/ثانية.")
        if st.button("حلل الفيديو", type="primary"):
            progress = st.progress(0.0, text="جاري تحليل الفيديو...")
            try:
                gif_bytes, stats, per_frame = process_video(
                    video_bytes, "." + uploaded_video.name.rsplit(".", 1)[-1].lower(),
                    engine, confidence, sample_fps, max_seconds,
                    progress_callback=lambda value: progress.progress(value, text="جاري تحليل الفيديو..."),
                )
                st.session_state["roadguard_video_result"] = {
                    "key": video_key, "gif": gif_bytes, "stats": stats, "per_frame": per_frame,
                }
                progress.empty()
            except Exception as exc:
                progress.empty()
                st.error(f"تعذر تحليل الفيديو: {exc}")

        saved = st.session_state.get("roadguard_video_result")
        if saved and saved["key"] == video_key:
            st.subheader("الفيديو بعد الكشف")
            gif_encoded = base64.b64encode(saved["gif"]).decode("ascii")
            st.markdown(f'<img src="data:image/gif;base64,{gif_encoded}" '
                        'style="width:100%;height:auto;" alt="نتيجة تحليل الفيديو">',
                        unsafe_allow_html=True)
            stats = saved["stats"]
            a, b, c, d = st.columns(4)
            a.metric("الإطارات المحللة", stats["frames_analyzed"])
            b.metric("حفر في الإطارات", stats["detections_by_class"].get("pothole", 0))
            c.metric("شقوق في الإطارات", stats["detections_by_class"].get("crack", 0))
            d.metric("مدة المعالجة", f"{stats['processing_seconds']} ث")
            st.caption("الأعداد تجمع ظهور الفئة في الإطارات المحللة؛ لا تمثل عدد الحفر أو الشقوق الفريدة.")
            st.download_button("تنزيل النتيجة المتحركة (GIF)", data=saved["gif"],
                               file_name="roadguard_video_result.gif", mime="image/gif")
            with st.expander("عدد المناطق في كل إطار"):
                st.dataframe(saved["per_frame"], use_container_width=True, hide_index=True)

else:
    st.info("اضغط Start واسمح باستخدام الكاميرا لعرض الكشف المباشر. أوقفه بزر Stop.")
    st.caption("الكاميرا تعمل عند فتح التطبيق على localhost أو عبر HTTPS. قد يقل معدل الإطارات إذا كان الجهاز مشغولاً.")
    try:
        from streamlit_webrtc import webrtc_streamer

        webrtc_streamer(
            key="roadguard-live-camera",
            video_frame_callback=partial(live_frame_callback, engine=engine, confidence=confidence),
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={"iceServers": []},
            async_processing=True,
        )
    except ImportError:
        st.error("دعم الكاميرا غير مثبت. شغّل: python -m pip install -r requirements.txt ثم أعد تشغيل التطبيق.")

st.divider()
st.caption("نموذج أولي أكاديمي. يجب مراجعة النتائج بشرياً ولا يصلح لاتخاذ قرارات سلامة الطرق.")
