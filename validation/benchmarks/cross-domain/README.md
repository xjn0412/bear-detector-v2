# Eight-dataset detection benchmark

The suite compares ten COCO-initialized detectors at 640 pixels: Bear v2 S and L, YOLO26s/m/l/x, and RT-DETRv4-S/M/L/X. Each dataset receives a separate fine-tune. The protocol uses batch 8 and a 100-epoch budget with automatic early stopping disabled. Bear v2 L on LoHi-WELD was manually stopped after epoch 97 and evaluated from epoch 11, its validation-best checkpoint. The other 79 runs completed 100 epochs. Each model's best validation checkpoint supplies its held-out test metrics.

| Dataset | Detection task | Coverage |
|---|---|---|
| CR7-DET | Seven surface-defect classes including inclusions, dents, oil spots and pits | 410 validation and 410 test images |
| GC10-DET | Ten metallic surface-defect classes including holes, oil spots and creases | 230 validation and 230 test images |
| NEU-DET | Six steel surface-defect classes including crazing, rolled-in scale and scratches | 181 validation and 181 test images |
| KSDD2 | One defect class on production surfaces, including defect-free examples | 233 validation and 1,004 test images |
| [LoHi-WELD](https://github.com/SylvioBlock/LoHi-Weld) | Four weld-bead defects captured by low- and high-resolution cameras during robotic welding | 1,467 train / 425 validation / 605 test after the paired-view audit |
| [Aquarium Combined](https://public.roboflow.com/object-detection/aquarium) | Seven animal classes photographed at two aquariums | 448 train / 127 validation / 63 test |
| [RSOD](https://github.com/RSIA-LIESMARS-WHU/RSOD-Dataset-) | Aerial detection of aircraft, oil tanks, playgrounds and overpasses | 658 train / 140 validation / 138 test (936 labelled images) |
| [MinneApple](https://rsn.umn.edu/MinneApple) | Detecting individual apples in orchard scenes with clustered fruit and occlusion | 548 train / 122 validation / 331 official test images |

## Expansion split provenance

- **LoHi-WELD.** Both resolutions use official fold 0 for training and inner validation and the authors’ separate test split. All 605 test images are retained. The official lists place some low-resolution views from the same capture in different splits. With test taking precedence over validation, and validation over training, the audit excluded 59 validation views and 466 training views. High-resolution production series occur across splits. One zero-area validation box was excluded. The authors allow research and commercial use with citation. [Authors’ data and terms](https://github.com/foxnz/LoHi-Weld)
- **Aquarium Combined.** The benchmark uses the ODinW raw release and its original three splits. The seven foreground classes retain their names. Two zero-area held-out annotations were excluded. All 63 held-out images remain in the evaluation. The source annotations specify CC BY 4.0. [ODinW Aquarium](https://huggingface.co/GLIPModel/GLIP/tree/main/odinw/Aquarium)
- **MinneApple.** The two held-back training sequences are `20150921_131346` and `20150921_131729`, selected by sorting the ten sequence IDs by SHA-256 before training. Each instance mask supplies one training or validation box. The 331 test images use the authors’ published detection boxes. The test annotations specify CC BY-NC-SA 3.0 US. [Official dataset](https://rsn.umn.edu/MinneApple)
- **RSOD (annotated subset).** Of 976 released images, 936 have VOC XML files. An upstream issue documents the same 40 missing playground labels. All ten models use the same 936 labelled images: 658 train, 140 validation and 138 test. We grouped byte-identical images and sorted groups by SHA-256 within each class before the 70/15/15 split. Capture-scene identifiers were unavailable. The labelled subset has 7,400 XML boxes. All 936 image hashes match a second distribution. Two images have box differences in that distribution, so the benchmark uses the original-format XML throughout. Metrics use this audited subset. [Authors’ dataset](https://github.com/RSIA-LIESMARS-WHU/RSOD-Dataset-) · [Missing-label report](https://github.com/RSIA-LIESMARS-WHU/RSOD-Dataset-/issues/2) · [Pinned source files](https://github.com/aaa989/Weed-Detection-System/tree/c266dfd22d6f291a3aee63facdd4ee01f099eb5e/backend/data/rsod) · [Cross-check distribution](https://huggingface.co/datasets/fybhlhaaa/RSOD)

## Scoring

Each dataset contributes one eighth of the overall score. We average the eight held-out bbox AP50:95 values in percentage points, using full-precision results before rounding. Validation AP, AP50 and AP75 are reported separately. An overall rank requires all eight held-out results for that model. The original four-dataset patience-20 mean is a separate baseline.

[Final eight-dataset ranking](../../../README.md#cross-dataset-detection-rankings) · [All 80 results and actual epoch counts](eight-dataset-results.csv) · [Eight-dataset means](eight-dataset-means.csv)

## Coverage

The four original datasets have published patience-20 measurements and verified fixed-100 results for all 40 model–dataset pairs. Expansion runs use each model’s original COCO checkpoint. The Aquarium RT-DETRv4-S result covers all 127 validation images and 63 held-out images. All 80 pairs have verified validation and held-out measurements. The expansion excludes an archived Aquarium pilot that used the CR7 warmup iteration count. Bear and RT-DETRv4 use three warmup epochs scaled to the training split.

[Four-dataset patience-20 results](../industrial-comparison.csv) · [Four-dataset fixed-100 results](fixed100-progress.csv) · [Expansion results and training lengths](expansion-progress.csv)


## Original four datasets at 100 epochs

The table gives each dataset equal weight. The checkpoint with the highest validation AP across training supplies each held-out score. The change column compares held-out AP against the original patience-20 benchmark.

| Model | Val AP | Val AP50 | Test AP | Test AP50 | Test AP75 | Test AP change vs patience 20 |
|---|---:|---:|---:|---:|---:|---:|
| Bear v2 L | 49.46 | 81.98 | 49.03 | 80.63 | 51.57 | 0.00 |
| RT-DETRv4-L | 48.28 | 79.65 | 48.58 | 78.51 | 51.34 | 0.00 |
| Bear v2 S | 48.14 | 81.24 | 47.23 | 77.60 | 47.27 | 0.00 |
| RT-DETRv4-X | 46.56 | 76.30 | 46.13 | 74.71 | 47.05 | 0.00 |
| RT-DETRv4-M | 47.74 | 78.67 | 45.99 | 77.03 | 46.23 | 0.00 |
| RT-DETRv4-S | 46.94 | 80.59 | 45.82 | 76.95 | 46.42 | 0.00 |
| YOLO26s | 41.58 | 75.14 | 38.60 | 70.35 | 36.76 | 0.08 |
| YOLO26m | 40.33 | 72.04 | 37.90 | 68.82 | 35.16 | 0.00 |
| YOLO26l | 40.37 | 71.40 | 36.91 | 67.58 | 34.26 | 0.09 |
| YOLO26x | 40.28 | 70.29 | 36.14 | 65.59 | 34.47 | 1.16 |

[All 40 validation and held-out results](fixed100-progress.csv) · [Four-dataset means and changes from patience 20](fixed100-four-dataset-means.csv)
