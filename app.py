from __future__ import annotations

from functools import partial
from hashlib import sha256
from io import BytesIO

import streamlit as st
from PIL import Image

from detector import DEFAULT_CONFIDENCE, MODEL_NAME, MODEL_PATH, class_keys_for_engine, predict
from video_support import live_frame_callback, process_video
from vision_utils import annotate

st.set_page_config(page_title="RoadGuard AI", page_icon="🛣️", layout="wide")

st.title("🛣️ RoadGuard AI")
st.caption("نظام تعليمي لاكتشاف الحفر وأنواع شقوق الطريق")

CLASS_LABELS_AR = {
    "pothole": "حفر",
    "longitudinal_crack": "شقوق طولية",
    "transverse_crack": "شقوق عرضية",
    "alligator_crack": "تشققات شبكية",
    "crack": "شقوق (غير محددة)",
}

with st.sidebar:
    st.header("الإعدادات")
    engine = st.selectbox(
        "محرك الكشف", ["auto", "yolo", "opencv"],
        format_func=lambda x: {"auto": "تلقائي", "yolo": "YOLO مدرّب", "opencv": "OpenCV تجريبي"}[x],
    )
    display_class_keys = class_keys_for_engine(engine)
    confidence = st.slider(
        "حد الثقة (YOLO)", 0.05, 0.95, DEFAULT_CONFIDENCE if MODEL_PATH.exists() else 0.45, 0.05,
        help="رفع الحد يقلل الإنذارات الكاذبة عادةً، لكنه قد يفوّت أضراراً واضحة بصعوبة.",
    )
    if MODEL_PATH.exists():
        segment_note = " + تقسيم الحفرة" if (MODEL_PATH.parent / "road_damage_pothole_seg.pt").is_file() else ""
        st.success(f"النموذج المتاح: {MODEL_NAME}{segment_note} — نسخة أولية، راجع النتائج")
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
            st.caption("الأحمر للحفر، البرتقالي للشقوق الطولية، الأصفر للشقوق العرضية، والبنفسجي للتشققات الشبكية. عند توفر وزن التقسيم تظهر منطقة الحفرة كتظليل أحمر.")
            metrics = st.columns(len(display_class_keys))
            for column, class_key in zip(metrics, display_class_keys):
                column.metric(CLASS_LABELS_AR.get(class_key, class_key), result["summary"].get(class_key, 0))
            st.caption(f"إجمالي المناطق المكتشفة: {len(result['detections'])}")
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
        options_left, options_right = st.columns(2)
        with options_left:
            sample_fps = st.select_slider("عدد الإطارات التي سنحللها في الثانية",
                                          options=[1, 2, 3], value=2)
        with options_right:
            max_seconds = st.select_slider("مدة التحليل من بداية الفيديو (ثانية)",
                                           options=[10, 20, 30, 60, 120], value=20)
        image_size = st.selectbox(
            "دقة فحص الإطار",
            [640, 480], index=0,
            format_func=lambda value: "640 تفصيلي (أدق وقد يستغرق وقتًا أطول)" if value == 640 else "480 سريع",
            help="اختر 640 للمقاطع التي يفوّت فيها النموذج التلف الكبير أو التفاصيل؛ اختر 480 لتحليل أسرع.",
        )
        show_original = st.checkbox("عرض الفيديو الأصلي", value=False)
        if show_original:
            st.video(video_bytes)
        st.caption("الناتج فيديو MP4 صامت وسلس. افتراضياً نفحص إطارين في الثانية على دقة أقل لتخفيف الحمل؛ زوّد المعدل لفحص أكثر تفصيلاً لكنه أبطأ.")
        analysis_key = sha256(
            f"{video_key}:{engine}:{confidence}:{sample_fps}:{max_seconds}:{image_size}".encode("utf-8")
        ).hexdigest()
        if st.button("حلل الفيديو", type="primary"):
            progress = st.progress(0.0, text="جاري تحليل الفيديو...")
            try:
                video_mp4, stats, per_frame = process_video(
                    video_bytes, "." + uploaded_video.name.rsplit(".", 1)[-1].lower(),
                    engine, confidence, sample_fps, max_seconds,
                    progress_callback=lambda value: progress.progress(value, text="جاري تحليل الفيديو..."),
                    image_size=image_size,
                )
                st.session_state["roadguard_video_result"] = {
                    "key": analysis_key, "video_mp4": video_mp4, "stats": stats, "per_frame": per_frame,
                }
                progress.empty()
            except Exception as exc:
                progress.empty()
                st.error(f"تعذر تحليل الفيديو: {exc}")

        saved = st.session_state.get("roadguard_video_result")
        if saved and saved["key"] == analysis_key:
            st.subheader("الفيديو بعد الكشف")
            st.video(saved["video_mp4"], format="video/mp4")
            st.caption("الأحمر للحفر، البرتقالي للشقوق الطولية، الأصفر للشقوق العرضية، والبنفسجي للتشققات الشبكية. وزن التقسيم الاختياري يظلل مساحة الحفرة بالأحمر.")
            stats = saved["stats"]
            meta = st.columns(3)
            meta[0].metric("الإطارات المحللة", stats["frames_analyzed"])
            meta[1].metric("معدل تشغيل الفيديو", f"{stats['output_fps']} إطار/ث")
            meta[2].metric("مدة المعالجة", f"{stats['processing_seconds']} ث")
            class_metrics = st.columns(len(display_class_keys))
            for column, class_key in zip(class_metrics, display_class_keys):
                column.metric(f"{CLASS_LABELS_AR.get(class_key, class_key)} في الإطارات",
                              stats["detections_by_class"].get(class_key, 0))
            st.caption("الأعداد تجمع ظهور كل نوع في الإطارات المحللة؛ لا تمثل عدد مواقع الضرر الفريدة.")
            st.caption(f"دقة تحليل الإطار: {stats['image_size']}px؛ رفعها قد يُظهر تفاصيل أكثر لكنه أبطأ.")
            st.download_button("تنزيل الفيديو الناتج (MP4)", data=saved["video_mp4"],
                               file_name="roadguard_video_result.mp4", mime="video/mp4")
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
