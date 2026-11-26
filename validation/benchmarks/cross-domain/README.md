# Eight-dataset detection benchmark

The suite compares ten COCO-initialized detectors at 640 pixels: Bear v2 S and L, YOLO26s/m/l/x, and RT-DETRv4-S/M/L/X. Each dataset receives a separate fine-tune. The fixed-budget protocol uses 100 epochs, batch 8 and disabled early stopping. Each model's best validation checkpoint supplies its held-out test metrics.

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

## Coverage

The four original datasets have published patience-20 measurements and a fixed-100 comparison in progress. Expansion runs use each model’s original COCO checkpoint. The Aquarium RT-DETRv4-S result covers all 127 validation images and 63 held-out images. Each results file includes verified model–dataset pairs as they finish. The expansion excludes an archived Aquarium pilot that used the CR7 warmup iteration count. Bear and RT-DETRv4 use three warmup epochs scaled to the training split.

[Four-dataset patience-20 results](../industrial-comparison.csv) · [Four-dataset fixed-100 progress](fixed100-progress.csv) · [Expansion fixed-100 progress](expansion-progress.csv)
