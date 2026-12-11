# RoadGuard AI

An educational computer vision project for detecting **potholes**, **longitudinal cracks**, **transverse cracks**, and **alligator cracking** in images, recorded videos, and a live camera stream. It includes a Streamlit interface, a FastAPI endpoint, YOLO training utilities, and a clearly labelled OpenCV demo fallback.

The repository includes `models/road_damage_yolo26s.pt` as its default detector and retains the project's two-class `models/best.pt` as a fallback. The default model's four labels remain distinct in the app: D00 longitudinal crack, D10 transverse crack, D20 alligator cracking, and D40 pothole. The included converter and short baseline-training path still merge the three crack types into one class; see the Arabic guide before training that fallback. See [README_AR.md](README_AR.md) and [the project report](docs/PROJECT_REPORT_AR.md) for details.

An optional pothole segmentation checkpoint can be placed at `models/road_damage_pothole_seg.pt`. When present, RoadGuard uses its pixel mask to outline potholes while keeping the default detector for cracks. Train that checkpoint with [the Colab notebook](train_pothole_seg_in_colab.ipynb); it uses the paired RGB/mask video dataset and reports metrics on the held-out test split. The source videos are top-down close-ups, so evaluation on dashcam footage is still required.

> This is a college prototype, not a road-safety or infrastructure inspection system. Its baseline scores are low and detections need human review.

## Quick start

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS/Linux, activate `.venv` and run `pip install -r requirements.txt` followed by `streamlit run app.py`.

Open the local URL printed by Streamlit and choose **Image**, **Recorded video**, or **Live camera**. Upload a JPG, PNG, or WEBP image, or a supported video (MP4, MOV, AVI, MKV, or WebM). Video inference runs on sampled frames in small batches and exports a smooth silent H.264 MP4 at up to 30 fps, carrying the latest detections between analyzed frames. Choose 640 px for more detail or 480 px for faster processing; 640 px can take longer on CPU. The original video preview is optional to keep the results page lighter. The live camera asks for browser permission and works on localhost or over HTTPS. The default engine uses the shipped YOLO weights. Select **OpenCV demo heuristic** only to show the non-trained fallback.

## Train a stronger model

The shipped `best.pt` is a short baseline trained on 20% of the Egypt export's training split for 10 epochs at 320 px on CPU. For a longer run, download the [Egypt road damage YOLO export](https://huggingface.co/datasets/Hanno100/RoadDamageDetection-Egypt) and extract it so the project contains:

```text
dataset/RDD.v8i.yolov8/
├── train/images/ and train/labels/
├── valid/images/ and valid/labels/
└── test/images/ and test/labels/
```

Then validate the labels and train/evaluate:

```powershell
python prepare_dataset.py --data data/egypt_rdd.yaml
python train.py --data data/egypt_rdd.yaml --epochs 50 --imgsz 640 --batch 16 --eval-split test
```

Training saves the best checkpoint to `models/best.pt` by default. `--device cpu` forces CPU training; omit `--device` to let Ultralytics choose an available accelerator. CPU training can take a long time. For a GPU workflow, open `train_in_colab.ipynb` in Google Colab and run its cells.

The original RDD2022 Pascal VOC data can also be converted to the project's two classes (`D40` → pothole; `D00`, `D10`, `D20` → crack):

```powershell
python convert_rdd.py --source "C:/datasets/RDD2022/Japan" --output dataset
python prepare_dataset.py --data data/rdd.yaml
python train.py --data data/rdd.yaml --epochs 50 --imgsz 640 --batch 16 --eval-split test
```

The converter accepts the nested `train/annotations/xmls` and `train/images` layout. Use `--copy-images` if hard links are unavailable. Keep the test split separate from training and tuning.

### Train pothole segmentation

The [Mendeley Pothole Videos v3 dataset](https://data.mendeley.com/datasets/5bwfg4v4cd/3) contains 619 paired RGB and binary-mask videos (CC BY 4.0). The included [Colab notebook](train_pothole_seg_in_colab.ipynb) downloads the archive in Colab, samples one frame in four, converts white pothole masks into polygon labels, and preserves the original train/validation/test split. It fine-tunes YOLO26s-seg and evaluates against the held-out test group. The local machine does not need the 1.03 GB archive or a GPU.

To prepare and train manually after obtaining the dataset archive:

```powershell
python prepare_pothole_seg.py --source "C:/datasets/pothole_video.zip" --output dataset/pothole_seg --stride 4
python train_pothole_seg.py --data dataset/pothole_seg/data.yaml --model yolo26s-seg.pt --epochs 80 --imgsz 640 --batch 4 --device 0
```

The segmentation weight is not bundled. Copy the trained `road_damage_pothole_seg.pt` to `models/` and restart the app. Credit the dataset in presentations and review `DATASET_ATTRIBUTION.md` for citation and license terms.

To train the four damage types separately, convert the Pascal VOC annotations in four-class mode. The output order is D00 longitudinal crack, D10 transverse crack, D20 alligator cracking, and D40 pothole. Start from the supplied four-class model and save a separate fine-tuned checkpoint; after it exists, the app prefers it automatically:

```powershell
python convert_rdd.py --source "C:/datasets/RDD2022/Japan" --output dataset/rdd_four_class --class-mode four
python prepare_dataset.py --data data/rdd_4class.yaml
python train.py --data data/rdd_4class.yaml --weights models/road_damage_yolo26s.pt --output-weights models/road_damage_4class.pt --epochs 50 --imgsz 640 --batch 8 --eval-split test
```

Use a GPU for practical training time. These four labels are available in the supplied community checkpoint; this fine-tuning command is for building a project-specific checkpoint from your own labelled RDD images, not a claim that it has already been trained.

## API

```powershell
uvicorn api:app --reload
```

Upload an image at `POST /predict` or open `http://127.0.0.1:8000/docs`. `GET /health` reports whether the API process is running.

## Current baseline results

The included weights were trained for 10 epochs on 570 training images (20% of the available training split), then evaluated on 356 held-out test images at 320 px using an Intel i7-10610U CPU:

| Metric | Test score |
|---|---:|
| Precision | 0.254 |
| Recall | 0.215 |
| mAP@50 | 0.155 |
| mAP@50:95 | 0.059 |

The app defaults to 0.15 confidence with YOLO26s to retain weaker predictions; this can increase false positives, so adjust the slider for each clip. The baseline defaults to 0.35. Raising the threshold can reduce false positives while missing real damage; it does not retrain the model or improve mAP. Better accuracy requires more diverse labelled images and a fresh evaluation on a held-out test split.

These are honest baseline measurements, not target performance. Crack recall is especially low. The project report includes per-class results, limitations, and future work.

## Data, model, and licensing

- Training images are not included. The Egypt export and its labels are available from [Hanno100 on Hugging Face](https://huggingface.co/datasets/Hanno100/RoadDamageDetection-Egypt). Credit the source and follow the dataset/export's terms before redistributing data or derived artifacts.
- The default `YOLO26s RDD-FRDC Distilled v2` checkpoint is from [TamAko783 on Hugging Face](https://huggingface.co/TamAko783/YOLO26s_RDD_FRDC_Distilled_v2), released under AGPL-3.0. Its model card reports self-reported validation metrics on a separate combined dataset; those numbers are not an evaluation of this project’s Egyptian dashcam clips. See [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md). The project and Ultralytics use the **AGPL-3.0** open-source route. Ultralytics states that its YOLO code and trained weights are covered by AGPL-3.0 for its open-source licensing route; see the [Ultralytics license guidance](https://www.ultralytics.com/license).
- Dataset metadata differs between the Hugging Face page and the archive's Roboflow YAML. See [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) and confirm the applicable dataset terms before redistributing the checkpoint.
- The OpenCV fallback is a thresholding heuristic. It can confuse shadows, pavement joints, or markings with damage; it is not a trained model.

See [LICENSE](LICENSE) and [README_AR.md](README_AR.md).
