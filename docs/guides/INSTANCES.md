# Instance segmentation and video tracking

The image and video runner uses BEAR detections in original image coordinates. Tracking works with boxes alone. The optional mask head predicts a separate foreground mask per detection using the highest-resolution neck feature. It is class-agnostic and tied to a specific detector checkpoint.

## Run

Start with the [T detector setup](../models/BEAR_V2_T.md#weights-and-inference). Video decoding additionally requires OpenCV, for example `python -m pip install opencv-python-headless`. Use a new output path for each run.

```bash
python tools/predict_instances.py --video clip.mp4 --checkpoint weights/bear-v2-t.pt \
  --classes configs/coco-classes.json --output results/tracks.jsonl
```

Each frame produces one JSON line with a zero-based frame number, dimensions and a detections list. When the file reports a positive frame rate, `time_s` is frame number divided by that rate. Each detection has `class_index`, `score`, clipped pixel `xyxy` coordinates and a video-local `track_id`. Supplying the matching class schema adds category IDs and names.

The tracker predicts motion with smoothed box-center velocity. It matches boxes of the same class by Hungarian assignment with a minimum IoU of 0.25. High-score matches run first. Scores from 0.10 to below 0.35 can recover an existing ID. Only detections at or above 0.35 can start an ID. Unobserved tracks stay eligible for 15 missing frames. Adjust `--threshold`, `--low`, `--iou` and `--max-age` as needed. Recreate or reset the tracker between streams. There is no appearance re-identification or camera motion compensation.

## Fit masks to a detector

The following short run trains only the ROI head. Use a COCO-format JSON with polygons or RLE masks. The training loader excludes crowd instances. The detector stays frozen in evaluation mode. Each box is jittered during training, then the head samples 14 × 14 features with ROIAlign and predicts a 28 × 28 foreground map with BCE and Dice loss.

```bash
python tools/train_masks.py --checkpoint weights/bear-v2-t.pt \
  --images /data/coco/train2017 --annotations /data/coco/annotations/instances_train2017.json \
  --steps 1500 --batch 8 --output weights/bear-v2-t-mask.pt
python tools/predict_instances.py --image assets/bear-input.jpg \
  --checkpoint weights/bear-v2-t.pt --mask-head weights/bear-v2-t-mask.pt \
  --classes configs/coco-classes.json --output results/instances.json
python tools/eval_masks.py --coco /data/coco --checkpoint weights/bear-v2-t.pt \
  --mask-head weights/bear-v2-t-mask.pt
```

Pass the same `--mask-head` to the video command for masks and IDs together. Decode a detection's `segmentation` using `pycocotools.mask.decode`. The mask covers the original image and uses COCO compressed RLE. For another detector, pass the matching `--config` and `--checkpoint` when fitting and predicting. Retrain its mask head. The loader checks the detector digest before use.

## Initial checks

| Model | Mask AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| T, 1,500 head updates | 39.33 | 64.86 | 40.50 | 21.22 | 43.13 | 56.92 |

This is an experimental result on all 5,000 COCO val2017 images at 640 × 640. Evaluation used predicted boxes, a 0.05 score threshold, up to 100 detections per image and the detector's class confidence as mask score. The detector's box AP is reported separately. Mask checkpoint SHA-256 is `f179707aed1dffc072dfaa2bd5175b8b7a6e1eeb82189059bcd1de75da155019`.

Run `python tests/test_instances.py` for CPU tests. The T integration was also checked on an eight-frame MJPEG sequence made by shifting COCO image 139 horizontally by two pixels per frame. Seventeen track IDs appeared in all frames and the masks decoded at source resolution. This checks interoperability on a simple translation. Real video tracking accuracy and ID switches remain unmeasured.
