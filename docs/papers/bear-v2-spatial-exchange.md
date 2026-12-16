# Bear Detector v2: Patch-aligned exchange between convolutional detail and transformer tokens for object detection

*Research manuscript draft · 27 November 2026*

## Abstract

A detector using 16-pixel Vision Transformer (ViT) patches must localize boundaries finer than its token grid. We study a two-way exchange between patch tokens and the first two stages of a pretrained ConvNeXt. At four depths, each token attends to the 16 stride-4 cells and four stride-8 cells aligned with its patch. The updated tokens then return context to both detail maps through spatially varying gates. At an input size of 640 × 640, Bear Detector v2 S and L achieve 57.93 and 63.33 bounding-box AP on COCO val2017, at 298.73 and 1,894.22 GFLOPs per image. In a transfer study of ten detectors on eight datasets, S and L achieve 48.29 and 51.39 mean held-out AP. L leads on four datasets, S leads on one, and RT-DETRv4 variants lead on three. These experiments characterize the complete detectors and the distribution of their transfer gains. Isolating the exchange operator’s contribution requires a controlled ablation.

## 1. Introduction

A single 16 × 16 patch can contain a defect boundary, part of a fruit, or an object and its background. A stride-4 convolutional representation assigns that same area 16 distinct grid locations. A ViT token can integrate distant context, but the detector still needs to decide which local evidence to retain. Bear addresses this problem twice at each interaction depth. The token selects detail within its own footprint, and each high-resolution location decides how much of the updated token context to accept.

We examine two questions. First, can one exchange geometry serve detectors with substantially different channel widths and transformer depths? Second, once the detectors have learned COCO, how consistently do their rankings transfer to smaller datasets? The first question motivates the architecture. The second requires per-dataset held-out results, since a single average can conceal where a detector loses. We report both accuracy and compute and identify the experiment needed to attribute a gain to the exchange itself.

## 2. Relationship to earlier work

Conformer [1] established parallel convolutional and transformer streams with repeated feature coupling. ViT-Adapter [2] introduced spatial priors into a plain ViT for dense prediction. ViT-CoMer [3] is especially close in its motivation and its bidirectional interaction between multiscale convolutional features and transformer features. DEIMv2 [4] already combines DINOv3 features with a spatial adapter for detection. These works establish the precedents for the backbone pairing, repeated interaction and adaptation to a detector.

Our architectural contribution is a specific choice of **where to read and how to write back**. The read has fixed, patch-aligned support at two resolutions, with learned attention over their concatenated cells. The write projects the updated ViT stream separately for each resolution and gates it using the receiving CNN feature. This pairing gives an explicit mapping between a patch and its fine-scale evidence. We study it within a detector built on ConvNeXt [5], DINOv3 [6] and the DEIM family. The eight-dataset comparison is a separate empirical contribution.

## 3. Method

### 3.1 From image coordinates to attention support

At 640 × 640, the ViT-S+/16 or ViT-L/16 produces a 40 × 40 grid of spatial tokens. A truncated ConvNeXt retains its stem and first two stages, yielding 160 × 160 and 80 × 80 feature maps. Separate projections map those feature maps into the exchange width. For token position $(i,j)$, the stride-4 window begins at $(4i,4j)$ and covers 4 × 4 cells. The stride-8 window begins at $(2i,2j)$ and covers 2 × 2 cells. These coordinates describe grid alignment; convolutional receptive fields can extend beyond the patch boundary.

The diagram follows one patch through one exchange. The other 1,599 patches use the same operation with their own aligned windows.

```mermaid
flowchart TD
    T["ViT patch token"] --> Q["Token query"]
    P2["4 × 4 stride-4 cells"] --> KV["20 key–value pairs"]
    P3["2 × 2 stride-8 cells"] --> KV
    Q --> A["Four-head local attention"]
    KV --> A
    A --> U["Updated patch token"]
    T --> U
    U --> R2["Project and resize to stride 4"]
    U --> R3["Project and resize to stride 8"]
    P2 --> G2["CNN gate and residual at stride 4"]
    R2 --> G2
    P3 --> G3["CNN gate and residual at stride 8"]
    R3 --> G3
```

Each attention head forms a query from the normalized token. Scale-specific projections provide keys and values, and one softmax spans all 20 positions. Thus a fine-scale cell and a coarse-scale cell compete for weight in the same head. With 1,600 patches, each head scores 32,000 patch–cell pairs per exchange. This count describes the local read only. ViT self-attention, projections, the neck and the decoder contribute separately to end-to-end compute.

### 3.2 Returning context to the detail maps

Let $t$ be a patch token, $d$ its concatenated multi-head detail read, and $X_s$ the detail map at stride $s$. The read updates the token by a learned residual projection. The return path uses the updated token grid $T'$ and a gate computed from the receiving map:

$$
t' = t + a \odot W_d d, \qquad
X'_s = X_s + b_s \odot \sigma(G_s X_s) \odot U_s(E_s\,\mathrm{LN}(T')).
$$

Here $E_s$ is a scale-specific projection, $U_s$ bilinearly resizes the 40 × 40 context grid, and $a,b_s$ are learned channel scales. The CNN gate varies across locations and channels, allowing two cells from the same patch to receive different updates. The final exchange also applies a residual feed-forward network to the pooled detail. The resulting P2 and P3 features retain CNN detail; the projected ViT grid supplies P4, and spatial downsampling supplies P5. A four-level feature pyramid feeds a six-layer decoder with 600 detection queries and six cross-attention sampling points per level.

| Setting at 640 × 640 | Bear v2 S | Bear v2 L |
|---|---:|---:|
| ConvNeXt detail backbone | Small, first two stages | Large, first two stages |
| Native C2 / C3 channels | 96 / 192 | 192 / 384 |
| ViT branch | S+/16, width 384 | L/16, width 1,024 |
| Exchange after ViT blocks | 3, 6, 9, 12 | 6, 12, 18, 24 |
| Exchange width / heads | 96 / 4 | 192 / 4 |
| Pyramid width | 192 | 384 |

The COCO L row below corresponds to the archived epoch-44 width-768 lineage. Its 192-channel *exchange* is distinct from its detection-side widths. A later L branch mixed backbone features into the upper half of a 768-channel head input. That branch supplies the downstream transfer checkpoint. Its best COCO result was 63.2607 AP, compared with 63.3315 for the earlier checkpoint. The sequential training history prevents a causal interpretation of this difference. [L checkpoint and architecture records](../../validation/training/legacy-l-mix-20261125/README.md)

## 4. Experimental design

**COCO.** Detection supervision used train2017, with external pretrained backbones. We report the calibrated exponential-moving-average checkpoint selected by bounding-box AP on all 5,000 val2017 images at 640 × 640. AP is measured on a 0–100 scale and averaged over IoU thresholds from 0.50 to 0.95. AP50 and AP75 use individual thresholds. COCO validation also served for checkpoint selection, so these figures describe selected validation performance. Compute is a deployed batch-one forward pass, counting two FLOPs per multiply–accumulate. [COCO dataset](https://cocodataset.org/) · [Counting conventions](../../docs/benchmarks/COMPLEXITY.md)

**Transfer.** Each of ten detectors was fine-tuned independently on each dataset from its own COCO checkpoint. All 80 runs used 640-pixel input, batch 8 and a budget of 100 epochs with early stopping disabled. Seventy-nine reached epoch 100. Bear L on LoHi-WELD was manually stopped after epoch 97 and evaluated from its validation-best epoch 11. Each model–dataset pair was selected by validation AP and then scored on its held-out split. We first compute AP within each dataset and then average the eight full-precision AP values with equal weight. This gives a 63-image Aquarium test split the same weight as the 1,004-image KSDD2 test split. The models retain their family-specific training procedures and pretrained weights. [Split definitions and training protocol](../../validation/benchmarks/cross-domain/README.md)

## 5. Results

### 5.1 COCO accuracy and cost

| Model | Selected epoch | AP | AP50 | AP75 | AP-small | Deployed parameters | GFLOPs/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bear v2 S | 71 | 57.93 | 75.71 | 63.43 | 40.33 | 44.47M | 298.73 |
| Bear v2 L | 44 | 63.33 | 80.75 | 69.47 | 47.23 | 394.81M | 1,894.22 |

Moving from S to L gives 5.40 AP overall, 6.04 AP75 and 6.90 AP-small, at approximately 6.34 times the deployed arithmetic. Several capacities and the training lineage change together. This comparison measures a system-level accuracy–cost tradeoff. The tables use deployed parameter counts consistently; the full training models contain 45.27M and 397.79M parameters, respectively. [S results and profile](../../validation/training/legacy-s-spatial-20261125/README.md) · [L results](../../docs/models/BEAR_V2_L.md) · [L deployment profile](../../validation/training/legacy-l-mix-20261125/epoch44-deploy-profile.json)

### 5.2 Transfer across eight datasets

| Model | Mean val AP | Mean test AP | Mean test AP50 | Mean test AP75 |
|---|---:|---:|---:|---:|
| Bear v2 L | 51.34 | 51.39 | 82.33 | 54.36 |
| Bear v2 S | 48.66 | 48.29 | 79.14 | 48.93 |
| RT-DETRv4-L | 48.29 | 47.62 | 78.31 | 49.39 |
| RT-DETRv4-X | 47.65 | 47.10 | 76.79 | 47.96 |
| RT-DETRv4-M | 47.17 | 45.67 | 76.11 | 46.20 |
| RT-DETRv4-S | 45.68 | 45.29 | 76.22 | 45.55 |
| YOLO26s | 44.47 | 42.81 | 74.76 | 42.35 |
| YOLO26m | 43.90 | 42.64 | 74.19 | 41.55 |
| YOLO26l | 44.37 | 42.38 | 73.45 | 41.52 |
| YOLO26x | 44.45 | 42.31 | 72.43 | 42.02 |

L leads the strongest external model by eight-dataset mean, RT-DETRv4-L, by 3.77 AP. S leads the same model by 0.67 AP, although RT-DETRv4-L scores higher at AP75. Differences in dataset composition matter. On the original four industrial datasets alone, the mean test AP is 49.03 for Bear L and 48.58 for RT-DETRv4-L, a gap of 0.45. The wider eight-dataset margin comes in substantial part from Aquarium and MinneApple.

| Held-out dataset | Bear S AP | Bear L AP | Best external model on this dataset | Its AP |
|---|---:|---:|---|---:|
| CR7-DET | 57.33 | 57.90 | RT-DETRv4-X | 57.97 |
| GC10-DET | 36.43 | 39.60 | RT-DETRv4-L | 41.64 |
| NEU-DET | 47.45 | 46.79 | RT-DETRv4-L | 47.71 |
| KSDD2 | 47.73 | 51.84 | RT-DETRv4-L | 47.17 |
| LoHi-WELD | 27.764 | 27.758 | RT-DETRv4-X | 27.002 |
| Aquarium Combined | 52.94 | 61.97 | YOLO26x | 53.65 |
| RSOD | 74.06 | 78.39 | RT-DETRv4-X | 75.46 |
| MinneApple | 42.61 | 46.88 | YOLO26x | 42.19 |

The external column selects the strongest external result separately for each dataset; it therefore represents several detectors. Bear L leads the full field on KSDD2, Aquarium, RSOD and MinneApple. RT-DETRv4 variants lead on CR7-DET, GC10-DET and NEU-DET. S edges L on LoHi-WELD by 0.0064 AP, too small a gap to interpret as a reliable model preference. As a sensitivity check, omitting each dataset in turn leaves Bear L’s seven-dataset mean advantage over the *fixed* RT-DETRv4-L comparator between 2.49 and 4.60 AP. This checks sensitivity to dataset membership; it does not estimate uncertainty across training seeds. [All 80 measurements](../../validation/benchmarks/cross-domain/eight-dataset-results.csv) · [Eight-dataset means](../../validation/benchmarks/cross-domain/eight-dataset-means.csv)

## 6. Limitations and a decisive test

The experiments establish that the full models transfer well on this suite. They leave open how much accuracy comes from patch alignment, the reverse gate, pretrained backbones, or detector capacity. L’s computational cost also limits comparisons with real-time systems. Latency requires measurements on the same hardware and precision. The repository separately records an earlier industrial latency protocol. [Timing protocol](../../validation/benchmarks/spatial-industrial-20261125/README.md)

A decisive ablation would use S and retain the same downstream dimensions in four arms. The first would fuse the two backbones only at the pyramid. The second would replace the 20-way attention read with uniform averaging on the same cells and retain the return gate. The third would keep the learned read and disable the ViT-to-CNN write. The fourth would use the complete exchange. Initial backbone weights, detection-head initialization, image order, optimizer updates, augmentation schedule and checkpoint-selection rule should be paired across arms. Repeating across seeds and reporting AP, AP75, AP-small and measured compute would separate the value of adaptive local selection from the value of returning context. These are proposed experiments.

The transfer suite records one outcome per model–dataset pair. Small test sets, particularly Aquarium, limit inference about a larger image population. LoHi-WELD retains some production-series overlap across splits despite its paired-view audit; RSOD lacks capture-scene identifiers. Checkpoint ancestry, external pretraining and model capacity also vary by family. Cross-model differences should be interpreted within the archived protocol.

## 7. Conclusion

Bear Detector v2 implements a four-depth, patch-aligned exchange with a fixed two-scale read and a gated return to fine-resolution feature maps. S and L reach 57.93 and 63.33 COCO AP. Their strongest empirical result is cross-domain transfer: they rank second and first among ten locally fine-tuned detectors by eight-dataset mean AP, with clear exceptions on individual industrial datasets. The next scientific question is whether adaptive selection of the 20 aligned cells and the reverse update each contribute under matched initialization and compute.

## References

1. Peng et al. *Conformer: Local Features Coupling Global Representations for Visual Recognition*. ICCV, 2021. [Paper](https://openaccess.thecvf.com/content/ICCV2021/html/Peng_Conformer_Local_Features_Coupling_Global_Representations_for_Visual_Recognition_ICCV_2021_paper.html)
2. Chen et al. *Vision Transformer Adapter for Dense Predictions*. ICLR, 2023. [Paper](https://arxiv.org/abs/2205.08534)
3. Xia et al. *ViT-CoMer: Vision Transformer with Convolutional Multi-Scale Feature Interaction for Dense Predictions*. CVPR, 2024. [Paper](https://arxiv.org/abs/2403.07392)
4. Huang et al. *Real-Time Object Detection Meets DINOv3*. 2025. [DEIMv2 paper](https://arxiv.org/abs/2509.20787)
5. Liu et al. *A ConvNet for the 2020s*. CVPR, 2022. [Paper](https://arxiv.org/abs/2201.03545)
6. Siméoni et al. *DINOv3*. 2025. [Paper](https://arxiv.org/abs/2508.10104)
7. Lin et al. *Microsoft COCO: Common Objects in Context*. ECCV, 2014. [Paper](https://arxiv.org/abs/1405.0312)

**Benchmark implementations.** [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) · [RT-DETRv4, archived revision](https://github.com/AIMIA-PKU/RT-DETRv4/tree/55fefaaed7efe2a5f72d0a18fd4e05965e35c292) · [Upstream notices and licenses](../../THIRD_PARTY.md)
