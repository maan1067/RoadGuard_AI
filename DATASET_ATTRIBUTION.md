# Dataset attribution and redistribution note

The baseline checkpoint was trained on an Egypt road-damage export hosted at:

- Dataset page: <https://huggingface.co/datasets/Hanno100/RoadDamageDetection-Egypt>
- Archive: `RDD.v8i.yolov8.zip`
- Export project identified inside the archive's `data.yaml`: <https://universe.roboflow.com/road-damage-detection-wgjj4/rdd-6706t/dataset/8>

The Hugging Face repository metadata and the `data.yaml` inside the archive state different licenses (Apache-2.0 and CC BY 4.0, respectively). The image archive is not included in this repository. Confirm the dataset creator's applicable terms and attribution requirements before redistributing the dataset or derived artifacts such as trained weights.

The project's AGPL-3.0 license covers this software and the Ultralytics YOLO model under the open-source licensing route; it does not replace the dataset's terms. See [LICENSE](LICENSE) and the [Ultralytics license guidance](https://www.ultralytics.com/license).


## Default YOLO26s checkpoint

`models/road_damage_yolo26s.pt` was obtained from [TamAko783/YOLO26s_RDD_FRDC_Distilled_v2](https://huggingface.co/TamAko783/YOLO26s_RDD_FRDC_Distilled_v2). The model card identifies an AGPL-3.0 license and four labels: D00 longitudinal crack, D10 transverse crack, D20 alligator cracking, and D40 pothole. The application preserves these four classes. The card reports mAP@50 0.692 on its own held-out combined validation set. This is self-reported and cannot be compared directly with the Egyptian dashcam sample or the baseline test split.

Checkpoint SHA-256: `1E7EBE925286B087D6912922BD093D157BFC9D47F47AFAB0C3DD086BD5A4B141`.
