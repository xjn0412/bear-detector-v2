# BEAR Detector v2 · White

[English](README.md) · [模型](#模型) · [实测对比](#实测对比) · [网络结构](#网络结构) · [Docker](#docker) · [安装](#安装) · [命令行与 Python](docs/guides/BEAR.md) · [历史模型](HISTORY.zh-CN.md) · [非商业免费使用](LICENSE.zh-CN.md) · [商业授权](COMMERCIAL.md)

[![BEAR v2 S 检测出 24 只北极熊幼崽，每个检测框标注类别 bear 和置信度，右上角显示总数。](assets/white-detected.jpg)](assets/white.jpg)

**White** 是 BEAR v2 的代号，灵感来自北极熊。BEAR v2 S 在这张 AI 生成的图片中检测出了全部 **24 只北极熊幼崽**。模型使用 COCO 的 `bear` 类别，置信度阈值为 0.50。

[查看原图](assets/white.jpg) · [检测框、类别与置信度](assets/white-detections.json) · [复现计数](#python)

BEAR v2 支持目标检测、视频跟踪、微调和模型导出。三款模型均使用 640 × 640 输入。选择 **T** 可获得最高的 BEAR 吞吐量，**S** 在速度与精度之间折中，**L** 的 COCO 精度最高。

## 模型

| 模型 | 参数量 | GFLOPs | COCO mAP | 吞吐量（张/秒） | FP16 权重 |
|---|---:|---:|---:|---:|---|
| [BEAR v2 T](docs/models/BEAR_V2_T.md) | 18.53M | 84.07 | **53.37** | 421.9 | [bear2t.pt · 37.4 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2t.pt) |
| [BEAR v2 S](docs/models/BEAR_V2_S_CN33.md) | 51.37M | 225.89 | **58.53** | 171.2 | [bear2s.pt · 103.3 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2s.pt) |
| [BEAR v2 L](docs/models/BEAR_V2_L_CONCAT.md) | 342.96M | 1,415.84 | **62.37** | 48.8 | [bear2l.pt · 687.8 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/bear2l.pt) |

检测训练使用 COCO train2017 标注，主干使用预训练或蒸馏权重。表中的 COCO mAP 是用发布版 FP16 权重在全部 5,000 张 COCO val2017 图片上以 FP32 推理测得的检测框 mAP50–95。S 使用第 90 轮的 EMA 权重，训练时验证得分为 58.59，发布版复测为 58.53。

吞吐量在 RTX 4090 上使用 PyTorch FP16 自动混合精度、批量 16 测得。GFLOPs 按单张 640 × 640 图片计算，每次乘加计为两次浮点运算。[计算脚本](tools/profile_v2.py) · [分项统计](validation/benchmarks/v2-compute.json)

[T & S · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/SHA256SUMS) · [L · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/SHA256SUMS) · [许可和第三方声明](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/BEAR-notices.zip)

**现有 T、S、L 权重**沿用发布时的[许可与限制](licenses/PROVENANCE.md)。商用前须逐项确认授权。

## 实测对比

<!-- transfer-results:start -->
### 优化后的训练方案 · 14 个数据集

| 模型 | 平均 mAP50–95 ↑ | 平均 mAP50 ↑ |
| --- | ---: | ---: |
| BEAR v2 L | **64.06** | **88.52** |
| BEAR v2 S | 63.13 | 88.13 |
| BEAR v2 T | 61.66 | 86.38 |

2026 年 12 月 19 日，三款模型分别从各自的 COCO 权重开始，在 14 个数据集上独立微调。42 次训练全部采用优化后的训练方案，结合数据增强和自适应优化。表中为各测试集检测框 AP 的等权平均值。每次训练固定随机种子 42，选用验证集 mAP50–95 首次达到最高值时的权重，连续 20 轮未提升即停止。

[评测方法与 15 款模型对比](validation/benchmarks/transfer-20261219-full/README.md) · [42 次测试结果](validation/benchmarks/transfer-20261219-full/scores.csv) · [历史评测](HISTORY.zh-CN.md)

<details>
<summary>各数据集的 mAP50–95</summary>

| 数据集 | BEAR v2 L | BEAR v2 S | BEAR v2 T |
| --- | ---: | ---: | ---: |
| NEU-DET | 41.06 | 40.80 | **43.20** |
| PCB | 39.76 | **42.61** | 34.72 |
| GC10-DET | **38.77** | 37.47 | 38.48 |
| CR7-DET | **60.68** | 60.37 | 60.32 |
| KSDD2 | **54.36** | 53.77 | 52.92 |
| Aquarium | **62.01** | 57.60 | 55.06 |
| Wildlife | **91.37** | 90.38 | 89.25 |
| BCCD | **65.33** | 64.57 | 64.94 |
| Pills | 93.23 | **93.69** | 92.34 |
| Penn–Fudan | **93.36** | 93.29 | 91.79 |
| Pothole | **62.75** | 62.41 | 57.52 |
| Maritime | 43.94 | 43.40 | **44.25** |
| Raccoon | **89.18** | 82.06 | 80.72 |
| Smoke | 61.08 | **61.42** | 57.68 |

</details>

<details>
<summary>各数据集的 mAP50</summary>

| 数据集 | BEAR v2 L | BEAR v2 S | BEAR v2 T |
| --- | ---: | ---: | ---: |
| NEU-DET | 73.24 | 73.01 | **75.65** |
| PCB | 84.65 | **87.77** | 73.65 |
| GC10-DET | **74.68** | 66.06 | 72.36 |
| CR7-DET | **89.82** | 89.34 | 89.43 |
| KSDD2 | 85.28 | **88.13** | 85.60 |
| Aquarium | **91.26** | 87.67 | 85.70 |
| Wildlife | **99.14** | 98.84 | 97.97 |
| BCCD | **92.91** | 91.30 | 92.59 |
| Pills | **99.97** | 99.77 | 99.73 |
| Penn–Fudan | 96.29 | **97.66** | 96.88 |
| Pothole | 86.90 | **87.31** | 82.37 |
| Maritime | 67.37 | **67.70** | 66.79 |
| Raccoon | **100.00** | **100.00** | 94.47 |
| Smoke | 97.82 | **99.32** | 96.11 |

</details>

<!-- transfer-results:end -->

## 网络结构

[![BEAR v2 双分支主干、三尺度融合和检测解码器](assets/bear-v2-architecture.svg)](assets/bear-v2-architecture.svg)

CNN 提取局部细节，视觉 Transformer（ViT）提供三个深度的特征。浅层特征上采样后与 CNN 特征拼接，形成 P3。中层和深层特征分别生成 P4 和 P5。三个尺度经双向融合后，DEIM 解码器使用 300 个目标查询预测类别和检测框。

## Docker

CUDA 13 镜像在 `/opt/bear/weights` 中内置 T、S、L 三款 FP16 权重，无需另行下载或挂载权重。镜像支持离线推理、内置跟踪器和 ONNX 导出。使用 NVIDIA GPU 运行示例，结果保存在当前目录下的 `runs/predict/`。

```bash
docker pull ghcr.io/xjn0412/bear-detector-v2:v2.3.0
docker run --rm --network none --gpus all -v "$PWD:/workspace" ghcr.io/xjn0412/bear-detector-v2:v2.3.0 \
  bear predict model=bear2l.pt source=/opt/bear/assets/bear-input.jpg half=true
```

[自定义数据集自动微调](docs/getting-started/ADAPTIVE.md) · [CPU 推理、挂载数据集与可选的 TensorRT 和 Ultralytics 跟踪器](docs/getting-started/DOCKER_V2.md)

## 安装

请使用 Python 3.10 及以上版本，并提前安装相互兼容的 PyTorch 和 torchvision。首次运行会自动下载所选权重并校验 SHA-256。

```bash
git clone --single-branch https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python -m pip install -e ".[export]"
bear predict model=bear2s.pt source=assets/white.jpg conf=0.50 device=cpu
```

标注图和 `results.jsonl` 保存在 `runs/predict/`。仅使用检测、训练和内置跟踪器时，可使用 `python -m pip install -e .` 安装。

## 命令行

```bash
bear predict model=bear2l.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4 tracker=bear
bear train model=bear2s.pt data=data.yaml recipe=auto batch=16 device=0
bear export model=bear2s.pt format=onnx
```

使用 `python -m pip install -e ".[tracking]"` 安装扩展跟踪器。选择 `tracker=ultralytics-tracker` 可结合 BEAR 的 P3 特征保持目标 ID。还可选择 `bytetrack`、`botsort` 或默认的 `bear`。[跟踪器选择](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 精度和速度](docs/guides/BEAR.md#fp16-weights-and-inference)

## Python

下面的示例统计模型检测到的熊。每个检测框都显示类别名和置信度，例如 `bear 79.2%`。右上角显示总数。

```python
from bear import BEAR

model = BEAR("bear2s.pt")
result = model.predict("assets/white.jpg", conf=0.50, device="cpu")[0]
bears = [d for d in result["detections"] if d["name"] == "bear"]
for detection in bears:
    print(f"{detection['name']} {detection['score']:.1%}")
count = len(bears)
print(f"Polar bears: {count}")

for frame in model.track("video.mp4", tracker="bear", stream=True, save=True):
    print(frame["frame"], [d["track_id"] for d in frame["detections"]])
```

```python
from bear import BEAR

best = BEAR("bear2s.pt").train(data="data.yaml", recipe="auto", batch=16, device=0)
detector = BEAR(best)
detector.predict("test.jpg", save=True)
detector.export(format="onnx")
```

训练支持 YOLO 检测数据集 YAML 和 COCO 2017 目录，需要 CUDA。推理和跟踪也支持 CPU。[数据集、输出与部署](docs/guides/BEAR.md) · [文档导航](docs/README.md)

## 许可与致谢

BEAR 原创代码及明确标注采用本许可的自有模型部分可[免费用于非商业用途](LICENSE.zh-CN.md)。企业内部生产、商业产品和服务须事先[申请并签署商业许可](COMMERCIAL.md)。第三方组件和历史发布保留各自条款。

感谢 DEIMv2、DEIM、D-FINE、RT-DETR、DINOv3、TinyFormer、ViT 和 ConvNeXt 团队。BEAR 集成了部分上游实现。[第三方声明](THIRD_PARTY.md) · [来源与权重记录](licenses/PROVENANCE.md)
