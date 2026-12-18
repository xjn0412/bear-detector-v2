# Attribution and license scope

This repository is a modified research integration, not a new implementation of every detector component. The vendored `source/` retains upstream file-level copyright notices and the exact DEIMv2 license at `source/LICENSE.md` (also copied to root `LICENSE.md`). Its non-commercial restriction is material: commercial deployment requires appropriate upstream permission. Do not describe this repository as MIT/Apache licensed as a whole.

| Material | Source / governing terms |
|---|---|
| Decoder, neck, criterion, training/data framework | [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2), retained LICENSE.md |
| Inherited detector components | [DEIM](https://github.com/Intellindust-AI-Lab/DEIM), [D-FINE](https://github.com/Peterande/D-FINE), [RT-DETR](https://github.com/lyuwenyu/RT-DETR); retained notices, respective upstream licenses |
| Pretrained backbone weights | [DINOv3](https://github.com/facebookresearch/dinov3), [DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license) |
| Backbone implementation/distribution | [timm](https://github.com/huggingface/pytorch-image-models), Apache2.0; [Base model card](https://huggingface.co/timm/convnext_base.dinov3_lvd1689m) |
| T local adapter and fusion | Adapted from [TinyFormer](https://github.com/mmpmmpmmpjosh/TinyFormer), [upstream notices](licenses/TinyFormer.txt). The T implementation reuses the vendored DEIMv2 ViT and detector components. |
| Dataset | [COCO](https://cocodataset.org/), annotation and image terms apply separately |

Modifications: ConvNeXt context/detail backbone integration; shared B/S/T configurations; runtime finite guards and decoderFP32 safety; strict arbitrary-class transfer/schema tooling; inference/evaluation/export utilities; portable bilinear sampling for TensorRT; documentation and tests. These modifications do not remove third-party restrictions. The FP16 T and S checkpoints use DINOv3 materials from Meta. The release includes the accompanying notices in `BEAR-notices.zip` and the CUDA image retains them under `/opt/bear`.

Copies of the DINOv3, DEIM, D-FINE and RT-DETR license texts are retained under `licenses/`. Their scope remains with the respective third-party materials.

## Optional tracking backends

The tracking extra integrates the [Ultralytics Python package](https://github.com/ultralytics/ultralytics) with its Ultralytics Tracker, ByteTrack and BoT-SORT implementations. See the [upstream license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) and the [Ultralytics licensing page](https://www.ultralytics.com/license). The published CUDA image omits this optional dependency. A local build can include it with `WITH_TRACKING=1`. The built-in BEAR tracker uses NumPy and SciPy.
