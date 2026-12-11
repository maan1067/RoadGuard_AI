# Dataset attribution and redistribution note

The baseline checkpoint was trained on an Egypt road-damage export hosted at:

- Dataset page: <https://huggingface.co/datasets/Hanno100/RoadDamageDetection-Egypt>
- Archive: `RDD.v8i.yolov8.zip`
- Export project identified inside the archive's `data.yaml`: <https://universe.roboflow.com/road-damage-detection-wgjj4/rdd-6706t/dataset/8>

The Hugging Face repository metadata and the `data.yaml` inside the archive state different licenses (Apache-2.0 and CC BY 4.0, respectively). The image archive is not included in this repository. Confirm the dataset creator's applicable terms and attribution requirements before redistributing the dataset or derived artifacts such as trained weights.

The project's AGPL-3.0 license covers this software and the Ultralytics YOLO model under the open-source licensing route; it does not replace the dataset's terms. See [LICENSE](LICENSE) and the [Ultralytics license guidance](https://www.ultralytics.com/license).

## Pothole segmentation training data

The optional `models/road_damage_pothole_seg.pt` checkpoint is intended to be trained from [Pothole Videos, Version 3](https://data.mendeley.com/datasets/5bwfg4v4cd/3), DOI `10.17632/5bwfg4v4cd.3`, by Muhammad Ihsan, Muhammad Alfian Amrizal, and Agus Harjoko (2024). The dataset contains 619 paired RGB and pixel-mask videos (train/validation/test) and is listed as CC BY 4.0. Its source paper states the masks use white for pothole and black for non-pothole. The Colab notebook samples frames while retaining the provided video-level splits.

Suggested citation: M. Ihsan, M. A. Amrizal, and A. Harjoko, “A pothole video dataset for semantic segmentation,” *Data in Brief*, vol. 53, 2024, DOI: [10.1016/j.dib.2024.110131](https://doi.org/10.1016/j.dib.2024.110131). Credit the dataset and license in reports or presentations. The dataset archive and resulting weights are not included in this repository.


## Default YOLO26s checkpoint

`models/road_damage_yolo26s.pt` was obtained from [TamAko783/YOLO26s_RDD_FRDC_Distilled_v2](https://huggingface.co/TamAko783/YOLO26s_RDD_FRDC_Distilled_v2). The model card identifies an AGPL-3.0 license and four labels: D00 longitudinal crack, D10 transverse crack, D20 alligator cracking, and D40 pothole. The application preserves these four classes. The card reports mAP@50 0.692 on its own held-out combined validation set. This is self-reported and cannot be compared directly with the Egyptian dashcam sample or the baseline test split.

Checkpoint SHA-256: `1E7EBE925286B087D6912922BD093D157BFC9D47F47AFAB0C3DD086BD5A4B141`.
