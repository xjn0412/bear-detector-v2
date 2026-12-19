# Third-party materials and acknowledgments

Thank you to the authors of DEIMv2, DEIM, D-FINE, RT-DETR, DETR, DINOv3, TinyFormer, ConvNeXt, ViT and the supporting libraries. BEAR integrates upstream implementations as well as ideas from research. The file headers and licenses identify their authors and applicable terms.

The [BEAR license](LICENSE.md) and any [commercial agreement](COMMERCIAL.md) apply only to rights held by the relevant BEAR licensor. Keep this document, the applicable licenses and all file notices with redistributions. See [source provenance and checkpoint status](licenses/PROVENANCE.md).

| Material | Source and terms |
|---|---|
| Training, data, decoder, neck and losses | [DEIMv2 historical snapshot](https://github.com/Intellindust-AI-Lab/DEIMv2/tree/add5bcdb499bf7b8a366bfeac1a47d3dc278de27) and its [license file](source/LICENSE.md). See the scope caveat in the provenance record. |
| Inherited detector components | [DEIM](licenses/DEIM-LICENSE.txt), [D-FINE](licenses/D-FINE-LICENSE.txt) and [RT-DETR](licenses/RT-DETR-LICENSE.txt). Retain the respective upstream notices. |
| Backbone, adapter, pretrained materials and covered derivatives | Meta [DINOv3](https://github.com/facebookresearch/dinov3) and its [agreement](licenses/DINOv3-LICENSE.md). For covered distributions supply that agreement and follow its redistribution terms. Acknowledge use in research publications. Check all use restrictions and trade controls. |
| T adapter and feature fusion | Adapted from [TinyFormer](https://github.com/mmpmmpmmpjosh/TinyFormer). See [upstream notices](licenses/TinyFormer.txt). |
| ViT, feature extraction and training utilities | [DETR](https://github.com/facebookresearch/detr), [DINOv2](https://github.com/facebookresearch/dinov2), [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection), [timm](https://github.com/huggingface/pytorch-image-models) and [TensorFlow](https://github.com/tensorflow/tensorflow) references. [Apache 2.0 text](licenses/RT-DETR-LICENSE.txt). Check individual model cards for weights. |
| Additional referenced code | [torchvision BSD notices](licenses/torchvision-LICENSE.txt) and [RobustViT MIT notice](licenses/RobustViT-MIT.txt) for the ViT implementation. |
| Data | [COCO](https://cocodataset.org/) annotations and underlying images have separate terms. Verify rights for each dataset used for training, evaluation or distribution. |
| Earlier releases | Retain their original notices, including the [DEIMv2 non-commercial license](licenses/DEIMv2-legacy.md) where applicable. |

BEAR changes include backbone integration, model configurations, precision controls, transfer learning tools, tracking, export, tests and documentation. Individual files identify changes in the vendored engine.

## Optional dependencies

The built-in tracker uses NumPy and SciPy. Installing the tracking extra or building with `WITH_TRACKING=1` adds [Ultralytics](https://github.com/ultralytics/ultralytics), including its implementations of ByteTrack and BoT-SORT. Review [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) or arrange appropriate [Ultralytics licensing](https://www.ultralytics.com/license) separately. The default v2 Docker build omits that extra. Check CUDA, TensorRT and all other runtime licenses for the exact product being delivered.

## 中文说明

感谢以上开源项目和研究团队。BEAR 使用了上游实现，相关代码和权重须遵守各自条款。分发时请保留原始版权声明与许可文件。BEAR 商业授权只覆盖授权方拥有相应权利的部分。旧版模型、DINOv3 材料及可选跟踪组件须分别核查。
