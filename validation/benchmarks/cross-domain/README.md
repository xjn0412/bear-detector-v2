# Eight-dataset detection benchmark

The suite compares ten COCO-initialized detectors at 640 pixels: Bear v2 S and L, YOLO26s/m/l/x, and RT-DETRv4-S/M/L/X. Each dataset receives a separate fine-tune. The fixed-budget protocol uses 100 epochs, batch 8 and disabled early stopping. Each model's best validation checkpoint supplies its held-out test metrics.

| Dataset | Detection task | Coverage |
|---|---|---|
| CR7-DET | Seven surface-defect classes including inclusions, dents, oil spots and pits | 410 validation and 410 test images |
| GC10-DET | Ten metallic surface-defect classes including holes, oil spots and creases | 230 validation and 230 test images |
| NEU-DET | Six steel surface-defect classes including crazing, rolled-in scale and scratches | 181 validation and 181 test images |
| KSDD2 | One defect class on production surfaces, including defect-free examples | 233 validation and 1,004 test images |
| [LoHi-WELD](https://github.com/SylvioBlock/LoHi-Weld) | Four weld-bead defects captured by low- and high-resolution cameras during robotic welding | 3,022 images in the source dataset |
| [Aquarium Combined](https://public.roboflow.com/object-detection/aquarium) | Seven animal classes photographed at two aquariums | 638 images in the source dataset |
| [RSOD](https://github.com/RSIA-LIESMARS-WHU/RSOD-Dataset-) | Aerial detection of aircraft, oil tanks, playgrounds and overpasses | 976 images in the source dataset |
| [MinneApple](https://rsn.umn.edu/MinneApple) | Detecting individual apples in orchard scenes with clustered fruit and occlusion | About 1,000 detection images with over 41,000 instances |

## Scoring

Each dataset contributes one eighth of the overall score. We average the eight held-out bbox AP50:95 values in percentage points, using full-precision results before rounding. Validation AP, AP50 and AP75 are reported separately. An overall rank requires all eight held-out results for that model. The original four-dataset patience-20 mean is a separate baseline.

## Coverage

The four original datasets have published patience-20 measurements and a fixed-100 comparison in progress. All 40 model–dataset pairs for LoHi-WELD, Aquarium Combined, RSOD and MinneApple are queued. New fixed-budget scores will be posted after split, checkpoint and evaluation checks.

[Original four-dataset measurements](../industrial-comparison.csv)
