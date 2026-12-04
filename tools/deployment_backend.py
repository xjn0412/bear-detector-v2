"""Shared GPU deployment loader; each benchmark process owns one model/context."""
import json
from pathlib import Path
from common import digest, load_model, Inference


def cuda_graph_backend(core, postprocessor):
    """One worker/stream per backend. Recapture when the input batch changes."""
    import torch
    from cuda_graph_inference import SpatialCudaGraph

    model = core.cuda().eval()
    post = postprocessor.cuda().deploy()
    runner = None

    @torch.inference_mode()
    def forward(images, sizes):
        nonlocal runner
        if sizes.shape != (images.shape[0], 2) or sizes.device != images.device:
            raise ValueError('Expected original image sizes [B, 2] on the input device')
        if runner is None or images.shape[0] != runner.input.shape[0]:
            runner = None  # release the previous graph pool before allocating another
            runner = SpatialCudaGraph(model, images)
        return post(runner(images), sizes)

    forward.precision_report = {'selected': 'cuda-graph-fp16', 'decoder': 'fp32'}
    return forward


def load_backend(backend, config, checkpoint, engine_path=None):
    import torch
    if backend != 'tensorrt':
        cfg, core = load_model(config, checkpoint, deploy=True)
        if backend == 'torch-cuda-graph':
            forward = cuda_graph_backend(core, cfg.postprocessor)
            return forward, int(cfg.yaml_cfg['num_classes']), {'inference_precision': forward.precision_report}
        model = Inference.create(core, cfg.postprocessor, backend == 'torch-amp').cuda().eval()
        return model, int(cfg.yaml_cfg['num_classes']), {'precision': 'Checked FP16 bulk + FP32 protected projections/context/decoder, with persistent FP32 fallback' if backend == 'torch-amp' else 'FP32', 'inference_precision': model.precision_report}
    import tensorrt as trt
    path = Path(engine_path)
    meta = json.loads((path.parent / 'export.json').read_text())
    if meta['checkpoint_sha256'] != digest(checkpoint) or meta['engine_sha256'] != digest(path):
        raise ValueError('Engine/checkpoint provenance mismatch')
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise RuntimeError('TensorRT deserialization failed')
    context = engine.create_execution_context()
    dtypes = {trt.float32: torch.float32, trt.float16: torch.float16,
              trt.int32: torch.int32, trt.int64: torch.int64, trt.bool: torch.bool}
    buffers = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        buffers[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device='cuda',
                                   dtype=dtypes[engine.get_tensor_dtype(name)])
        context.set_tensor_address(name, buffers[name].data_ptr())

    def forward(images, sizes):
        buffers['images'].copy_(images)
        buffers['orig_target_sizes'].copy_(sizes)
        if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT execute failed')
        predictions=tuple(buffers[n] for n in ['labels', 'boxes', 'scores'])
        if not torch.isfinite(predictions[1]).all() or not torch.isfinite(predictions[2]).all():
            raise FloatingPointError('Nonfinite TensorRT predictions; use torch-fp32 and rebuild/validate the engine')
        return predictions
    # Retain all TensorRT owners in the closure for the lifetime of forward.
    forward.owners = (logger, runtime, engine, context, buffers)
    return forward, int(meta['classes']), {'tensorrt': trt.__version__, 'precision': meta['precision'],
        'engine_sha256': meta['engine_sha256']}


def image_tensor(path):
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert('RGB')
        w, h = im.size
        x = torch.from_numpy(np.array(im.resize((640, 640), Image.Resampling.BILINEAR), copy=True))
    x = x.permute(2, 0, 1).float() / 255
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    std = torch.tensor([.229, .224, .225])[:, None, None]
    return (x - mean) / std, torch.tensor([w, h], dtype=torch.int64)
