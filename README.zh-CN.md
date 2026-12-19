# BEAR Detector v2 · White

[English](README.md) · [模型](#模型) · [实测对比](#实测对比) · [网络结构](#网络结构) · [Docker](#docker) · [安装](#安装) · [命令行与 Python](docs/guides/BEAR.md) · [历史模型](HISTORY.zh-CN.md) · [非商业免费使用](LICENSE.zh-CN.md) · [商业授权](COMMERCIAL.md)

[![BEAR v2 S 用编号 01 至 24 的检测框标出北极熊幼崽，右上角显示总数 24。](assets/white-detected.jpg)](assets/white.jpg)

**White** 是 BEAR v2 的代号，灵感来自北极熊。BEAR v2 S 在这张 AI 生成的图片中检测出了全部 **24 只北极熊幼崽**。模型使用 COCO 的 `bear` 类别，置信度阈值为 0.50。

[查看原图](assets/white.jpg) · [检测框与置信度](assets/white-detections.json) · [复现计数](#python)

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

### COCO val2017 · 640 × 640

以下 15 个检测器是本轮迁移评测的起点，按框 mAP50–95 排序。BEAR v2 使用发布权重实测，其余模型引用各自官方结果。Objects365 列只记录检测器是否使用该数据集预训练，主干预训练和教师蒸馏另计。

| 模型 | 框 AP ↑ | 使用 Objects365 预训练 | 参数量 (M) | GFLOPs | 延迟 (ms) ↓ | 吞吐量 (张/秒) ↑ |
|---|---:|:---:|---:|---:|---:|---:|
| **BEAR v2 L** | **62.37** | 否 | 342.96 | 1415.84 | 27.71 | 48.8 |
| H2-DETR-X | 59.0 | 否 | 53.60 | 261 | 19.10 | 217.1 |
| **BEAR v2 S** | 58.53 | 否 | 51.37 | 225.89 | 28.02 | 171.2 |
| H2-DETR-L | 57.9 | 否 | 33.39 | 152 | 19.12 | 312.5 |
| YOLO26x | 57.5 | 是 | 58.99 | 194.4 | 13.66 | 267.0 |
| RT-DETRv4-X | 57.0 | 否 | 63.01 | 202 | 25.72 | 228.8 |
| H2-DETR-M | 56.0 | 否 | 20.00 | 99 | 16.15 | 411.0 |
| RT-DETRv4-L | 55.4 | 否 | 31.49 | 91 | 21.85 | 370.8 |
| YOLO26l | 55.0 | 是 | 26.30 | 86.8 | 13.60 | 496.4 |
| RT-DETRv4-M | 53.7 | 否 | 19.79 | 57 | 18.02 | 382.8 |
| **BEAR v2 T** | 53.37 | 否 | 18.53 | 84.07 | 19.13 | 421.9 |
| H2-DETR-S | 53.1 | 否 | 10.15 | 55 | 15.85 | 621.1 |
| YOLO26m | 53.1 | 是 | 21.90 | 68.4 | 9.82 | 598.8 |
| RT-DETRv4-S | 49.8 | 否 | 10.52 | 25 | 14.68 | 628.9 |
| YOLO26s | 48.6 | 是 | 10.01 | 20.9 | **9.52** | **1328.0** |

**Objects365 与权重选择**

- **BEAR v2** 和 [RT-DETRv4](https://github.com/AIMIA-PKU/RT-DETRv4/blob/55fefaaed7efe2a5f72d0a18fd4e05965e35c292/README.md) 的检测标注来自 COCO train2017。[RT-DETRv4 论文](https://arxiv.org/html/2510.25257v2#S4.T1)列出了计算量和训练设置。
- [YOLO26](https://docs.ultralytics.com/models/yolo26/) 的四个型号均按照[官方配方](https://docs.ultralytics.com/guides/yolo26-training-recipe/)在 Objects365v1 上预训练 150 轮，再用 COCO 微调。表中使用默认检测头的 AP。
- [H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/README.md#coco2017-validation-results) 同时报告了两种训练方案。本轮使用公开的仅 COCO 检测权重。另加 Objects365 预训练后，S、M、L、X 的官方 AP 分别为 **55.1、58.0、60.0、61.0**，对应权重在所引版本中未公开。

参数量与速度来自同一批权重。我们在 RTX 4090 上用 PyTorch FP16 自动混合精度测量前向推理，延迟按批量 1、吞吐量按批量 16 计算，均不含预处理和外部后处理。GFLOPs 来自 [BEAR 计算记录](validation/benchmarks/v2-compute.json)和各模型官方资料，统计口径可能不同。

[对比数据与权重 SHA-256](validation/benchmarks/coco-640.csv) · [测速方法与原始记录](validation/benchmarks/transfer-20261218/README.md#rtx-4090-inference)

<!-- transfer-results:start -->

### 迁移评测 · 14 个数据集

**新一轮迁移评测正在进行。** 15 个模型分别从 COCO 权重开始，在相同的 14 个数据划分上独立微调，共 210 次。YOLO26、H2-DETR 和 RT-DETRv4 使用各自的训练器，BEAR v2 按模型规模和训练图像数调整微调参数。

所有数据集均以验证集框 mAP50–95 选择权重。连续 20 轮未严格提高即停止，再用最佳权重评测独立测试集。待全部结果核验后公布排名。

[本轮评测方案](validation/benchmarks/transfer-20261219/README.md) · [查看上一轮完整结果与逐数据集表格](HISTORY.zh-CN.md)

<!-- transfer-results:end -->

## 网络结构

[![BEAR v2 双分支主干、三尺度融合和检测解码器](assets/bear-v2-architecture.svg)](assets/bear-v2-architecture.svg)

CNN 提取局部细节，视觉 Transformer（ViT）提供三个深度的特征。浅层特征上采样后与 CNN 特征拼接，形成 P3。中层和深层特征分别生成 P4 和 P5。三个尺度经双向融合后，DEIM 解码器使用 300 个目标查询预测类别和检测框。

## Docker

CUDA 13 镜像在 `/opt/bear/weights` 中内置 T、S、L 三款 FP16 权重，无需另行下载或挂载权重。镜像支持离线推理、内置跟踪器和 ONNX 导出。使用 NVIDIA GPU 运行示例，结果保存在当前目录下的 `runs/predict/`。

```bash
docker pull ghcr.io/xjn0412/bear-detector-v2:v2.2.0
docker run --rm --network none --gpus all -v "$PWD:/workspace" ghcr.io/xjn0412/bear-detector-v2:v2.2.0 \
  bear predict model=bear2l.pt source=/opt/bear/assets/bear-input.jpg half=true
```

[CPU 推理、挂载数据集与可选的 TensorRT 和 Ultralytics 跟踪器](docs/getting-started/DOCKER_V2.md)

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
bear train model=bear2s.pt data=data.yaml epochs=30 batch=8 imgsz=640 lr0=0.0001 device=0
bear export model=bear2s.pt format=onnx
```

使用 `python -m pip install -e ".[tracking]"` 安装扩展跟踪器。选择 `tracker=ultralytics-tracker` 可结合 BEAR 的 P3 特征保持目标 ID。还可选择 `bytetrack`、`botsort` 或默认的 `bear`。[跟踪器选择](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 精度和速度](docs/guides/BEAR.md#fp16-weights-and-inference)

## Python

下面的示例统计模型检测到的熊。首页示例图根据同一组检测结果为每个框编号，并在右上角显示总数。

```python
from bear import BEAR

model = BEAR("bear2s.pt")
result = model.predict("assets/white.jpg", conf=0.50, device="cpu")[0]
count = sum(d["name"] == "bear" for d in result["detections"])
print(f"Polar bears: {count}")

for frame in model.track("video.mp4", tracker="bear", stream=True, save=True):
    print(frame["frame"], [d["track_id"] for d in frame["detections"]])
```

```python
from bear import BEAR

last = BEAR("bear2s.pt").train(data="data.yaml", epochs=30, batch=8, lr0=1e-4, device=0)
detector = BEAR(last)
detector.predict("test.jpg", save=True)
detector.export(format="onnx")
```

训练支持 YOLO 检测数据集 YAML 和 COCO 2017 目录，需要 CUDA。推理和跟踪也支持 CPU。[数据集、输出与部署](docs/guides/BEAR.md) · [文档导航](docs/README.md)

## 许可与致谢

BEAR 原创代码及明确标注采用本许可的自有模型部分可[免费用于非商业用途](LICENSE.zh-CN.md)。企业内部生产、商业产品和服务须事先[申请并签署商业许可](COMMERCIAL.md)。第三方组件和历史发布保留各自条款。

感谢 DEIMv2、DEIM、D-FINE、RT-DETR、DINOv3、TinyFormer、ViT 和 ConvNeXt 团队。BEAR 集成了部分上游实现。[第三方声明](THIRD_PARTY.md) · [来源与权重记录](licenses/PROVENANCE.md)
