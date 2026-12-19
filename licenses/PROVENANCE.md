# BEAR source and model provenance

## Engine migration

The detector engine is based on [DEIMv2 at add5bcd](https://github.com/Intellindust-AI-Lab/DEIMv2/tree/add5bcdb499bf7b8a366bfeac1a47d3dc278de27), before the [license change](https://github.com/Intellindust-AI-Lab/DEIMv2/commit/bb64e5e1ede52479dcbf8e53ad0586d2131fe0a3). The [historical README](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/add5bcdb499bf7b8a366bfeac1a47d3dc278de27/README.md) displays an Apache 2.0 badge. The [original license file](../source/LICENSE.md) contains the Apache 2.0 text and names “DEIM”. Confirm the scope for the exact DEIMv2 files before relying on this history for commercial delivery. The snapshot does not establish permission for weights, later changes or separately licensed files.

Of 86 engine files, 77 match the pinned archive byte for byte. Seven retain BEAR adaptations to precision, query sizing, feature projection, top-k selection, distributed setup and checkpoint loading from [the pre-migration BEAR tree](https://github.com/xjn0412/bear-detector-v2/tree/e353de2da5732dc06a47ef0d0d83e097c5f80b21). The training profiler is a BEAR replacement using PyTorch counters. The optional LiteEncoder replaces the block previously attributed to YOLOv6 with spatial averaging and a named projection. The training entry point matches upstream. The requirements file redirects to BEAR dependencies.

[Source checksums](source.json) cover the engine, training entry point, requirements and upstream license. Compare raw archive files without line-ending conversion. From the BEAR repository root run the following commands.

```bash
python tools/verify_source.py
python tools/verify_source.py --upstream /path/to/extracted-DEIMv2-add5bcdb499bf7b8a366bfeac1a47d3dc278de27
```

## Checkpoints and images

These public downloads predate the migration. Their original release notices, [DEIMv2 terms where applicable](DEIMv2-legacy.md) and [DINOv3 terms](DINOv3-LICENSE.md) remain relevant. The same review applies to older FP32 weights, historical branches, fine-tunes and images containing them. **No listed checkpoint has been cleared for commercial use by this migration.**

| File | Original release | SHA-256 |
|---|---|---|
| bear2t.pt | [v2.1.0](https://github.com/xjn0412/bear-detector-v2/releases/tag/v2.1.0) | `ad854dce042d5f9145bf783534b517d1d3ab7f770375e1e78d89aafdc87915ce` |
| bear2s.pt | [v2.1.0](https://github.com/xjn0412/bear-detector-v2/releases/tag/v2.1.0) | `3e20eb2363673052d0630da044125f916d6879d55687088e356fecef4b01ecc5` |
| bear2l.pt | [v2.2.0](https://github.com/xjn0412/bear-detector-v2/releases/tag/v2.2.0) | `de3a85ae52685da50e0f9795ecf5deede82f760bda04e636918e6e91a6793f4e` |

A CPU compatibility check loaded each of these verified files strictly before and after the migration. For the repository sample image resized to 640 × 640 in RGB, scaled to [0, 1] and run in FP32 evaluation mode with PyTorch 2.12.0, logits and boxes matched exactly for each variant. This single-image check measures compatibility only.

## Before issuing a commercial model license

1. Identify the licensor and confirm authority over the specific BEAR contributions, including contributor agreements.
2. Record the source revision, training recipe, initial checkpoint, teacher and backbone sources, data permissions, exports and file hashes. Check each dependency and intended use against the applicable terms.
3. Obtain any required written permissions or replace restricted inputs and retrain from cleared sources. Record the outcome for each artifact. Review the DINOv3 redistribution requirements for any covered derivative.
4. For an eligible release, explicitly identify the BEAR-owned portions under the [non-commercial license](../LICENSE.md). Bundle all notices and use the [commercial agreement](../COMMERCIAL.md) for the authorized scope. Do not include a checkpoint based on its filename alone.

## 中文摘要

本次迁移使用许可变更前的 DEIMv2 源码。历史许可正文使用了 DEIM 名称，商业交付前仍须确认具体适用范围。现有 T、S、L 权重、微调版本及旧镜像沿用原条款。商用前须逐一核实代码、预训练权重、教师模型、数据与交付文件的权利，并取得必要许可。
