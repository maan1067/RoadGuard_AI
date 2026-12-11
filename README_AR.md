# RoadGuard AI — نظام اكتشاف تلف الطرق

مشروع Computer Vision تعليمي يكتشف **الحفر** و**الشقوق** في صور الطرق. يحتوي على واجهة Streamlit، واجهة API اختيارية، مسار تدريب YOLOv8، وبديل OpenCV يعمل دون أوزان مدرّبة. أوزان النموذج الأولي موجودة في `models/best.pt`.

> ملاحظة أكاديمية: وضع OpenCV استدلال تجريبي قائم على خصائص الصورة وليس نموذجاً مدرّباً؛ لا تستخدم نتائجه كقياسات ميدانية. يتطلب الكشف المعتمد تدريب YOLO على مجموعة بيانات مناسبة.

## تشغيل سريع

```bash
python -m venv .venv
```

PowerShell على Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Linux أو macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

افتح العنوان المحلي الظاهر في الطرفية وارفع صورة طريق. اختر المحرك من الشريط الجانبي. سيستخدم المحرك المدرب `models/best.pt` إذا وُجد، وإلا يستخدم OpenCV التجريبي.

## بنية المشروع

```text
roadguard-ai/
├── app.py                  # واجهة رفع الصور وعرض الصناديق والنتائج
├── api.py                  # REST API اختياري عبر FastAPI
├── detector.py             # كشف YOLO وبديل OpenCV
├── train.py                # تدريب YOLOv8 على بياناتك
├── convert_rdd.py           # تحويل علامات RDD2022 من VOC إلى YOLO وفئتين
├── prepare_dataset.py       # فحص تقسيمات YOLO وتقرير الفئات
├── requirements.txt
├── data/rdd.yaml           # إعداد RDD2022 بعد التحويل
├── data/egypt_rdd.yaml     # إعداد تصدير بيانات الطرق المصرية
├── models/best.pt          # أوزان النموذج الأولي
├── docs/PROJECT_REPORT_AR.md
└── LICENSE                 # AGPL-3.0
```

## تدريب النموذج

النسخة الجاهزة تستخدم عينة من مجموعة طرق مصرية بصيغة YOLO. لإعادة تدريبها كاملاً، نزّل [مجموعة البيانات](https://huggingface.co/datasets/Hanno100/RoadDamageDetection-Egypt) وفكها بحيث يظهر المجلد `dataset/RDD.v8i.yolov8/` بجوار ملفات المشروع. الدفتر `train_in_colab.ipynb` يشرح التدريب الكامل على Google Colab لمن يفضل GPU سحابياً.

1. بعد الحصول على RDD2022 وفك ضغطه إلى مجلد يحوي `Annotations/` و`JPEGImages/`، شغّل المحوّل. فهو يجمع D00/D10/D20 في `crack` وD40 في `pothole`، ويقسم البيانات إلى تدريب/تحقق/اختبار:

```bash
python convert_rdd.py --source "C:/datasets/RDD2022/Japan" --output dataset
```

يمكن استخدام `--copy-images` عند الحاجة إلى نسخ الصور بدلاً من الروابط الصلبة. إذا كانت لديك بيانات معلّمة بصيغة YOLO، تخطَّ خطوة التحويل وضعها مباشرة في `images/train`, `images/val`, `images/test` مع ملفات العلامات المطابقة.
2. عدّل `path` في `data/rdd.yaml` إلى مجلد `dataset` إذا وضعته في مكان مختلف، ثم شغّل:

```bash
python prepare_dataset.py --data data/rdd.yaml
python train.py --data data/rdd.yaml --epochs 80 --imgsz 640
```

تم تدريب نموذج أولي على 20% من صور التدريب (570 صورة) لمدة 10 حقب، بدقة 320 وعلى CPU. أفضل أوزانه موجودة في `models/best.pt`. أسماء الفئات `crack` و`pothole`. راجع تقرير المشروع لمقاييس الاختبار؛ النموذج أساس تعليمي ودقته محدودة.

لإعادة التدريب على كامل البيانات أو تجربة إعدادات أخرى:

```bash
python train.py --data data/rdd.yaml --epochs 50 --imgsz 640 --batch 8
```

لمجموعة البيانات المصرية المذكورة أعلاه استخدم `data/egypt_rdd.yaml`، وأضف `--eval-split test` لقياس النتيجة على مجموعة الاختبار بعد التدريب. السكربت ينسخ أفضل وزن تلقائياً إلى `models/best.pt`.

أضف `--fraction 0.2` لتشغيل تدريب أقصر على 20% من صور التدريب. قد يستغرق التدريب على CPU وقتاً طويلاً.

### مجموعة بيانات مقترحة

يمكن استخدام RDD2022 (Road Damage Dataset 2022) أو صور ميدانية مرخّصة ومعلّمة. المصدر الرسمي يوفر صور التدريب وتعليقات Pascal VOC؛ المحوّل المرفق يحول الفئات الأربع إلى فئتي المشروع. تحقق من ترخيص البيانات وشروط استخدامها. بيانات التدريب غير مرفقة، لكن أوزان النموذج الأولي مرفقة.

## واجهة API

```bash
uvicorn api:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@road.jpg"
```

الناتج JSON يحوي `detections` و`summary` و`engine`. ويمكن فتح `/docs` لتجربة API تفاعلياً.

## التقييم الأكاديمي

على مجموعة الاختبار، حقق خط الأساس الحالي Precision ‏0.254 وRecall ‏0.215 وmAP@50 ‏0.155 وmAP@50:95 ‏0.059. هذه نتيجة متواضعة لتدريب قصير على عينة صغيرة، وليست دليلاً على جاهزية ميدانية. سجّل المقاييس لكل فئة وزمن الاستدلال، ولا تستخدم مجموعة الاختبار لضبط الإعدادات. تفاصيل التجربة في `docs/PROJECT_REPORT_AR.md`.

## حدود الاستخدام

هذا نموذج أولي تعليمي وليس نظاماً معتمداً لتقييم سلامة الطرق. جودة الكشف مرتبطة بجودة البيانات والإضاءة وزاوية التصوير. راجع كل تنبيه بشرياً.

## GitHub والترخيص

المشروع مرخّص تحت AGPL-3.0، وملف `models/best.pt` مرفق. لا ترفع مجلد `.venv` أو `runs` أو بيانات الصور؛ ملف `.gitignore` يستثنيها. راجع شروط مجموعة البيانات قبل إعادة توزيعها أو أوزان مشتقة منها.

توجد معلومات ترخيص مختلفة بين صفحة مجموعة البيانات وملف YAML داخل الأرشيف؛ راجع [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) وتأكد من الشروط قبل النشر العام للأوزان.
