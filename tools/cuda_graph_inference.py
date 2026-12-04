"""FP16 CUDA Graph replay for deployed 640px Bear Spatial S and L models."""
from contextlib import ExitStack
from unittest.mock import patch

import torch


class SpatialCudaGraph:
    """Capture once per deployed model, device, stream and fixed batch size."""
    @torch.inference_mode()
    def __init__(self, model, example):
        if model.training or not hasattr(model.decoder.decoder, 'project'):
            raise ValueError('Expected an eval-mode model converted with deploy()')
        if (not example.is_cuda or example.dtype != torch.float32
                or example.ndim != 4 or example.shape[1:] != (3, 640, 640)
                or example.shape[0] < 1):
            raise ValueError('Expected a CUDA FP32 batch of shape [B, 3, 640, 640]')
        if next(model.parameters()).device != example.device:
            raise ValueError('Model and input must be on the same CUDA device')
        if not hasattr(model.backbone, "head_blend") or not hasattr(model.backbone, "vit"):
            raise ValueError("The CUDA Graph backend requires a spatial S or L model")
        self.model = model
        self.stream = torch.cuda.current_stream(example.device)
        self.input = example.contiguous().clone()
        self.graph = torch.cuda.CUDAGraph()

        with torch.cuda.device(example.device), ExitStack() as changes:
            # The trained exchange scalar is constant for inference. Reading
            # it from a CUDA tensor inside forward would synchronize capture.
            backbone = model.backbone
            blend = backbone.head_blend
            backbone.head_blend = blend.cpu()
            changes.callback(setattr, backbone, 'head_blend', blend)
            # These ViT projections execute under FP16 autocast on every forward.
            # Materialize their exact FP16 weights once for this capture.
            self.projection_weights = []
            for module in backbone.vit.modules():
                if type(module) in (torch.nn.Linear, torch.nn.Conv2d):
                    for name in ('weight', 'bias'):
                        value = getattr(module, name)
                        if value is not None:
                            packed = torch.nn.Parameter(value.to(torch.float16), requires_grad=False)
                            self.projection_weights.append(packed)
                            setattr(module, name, packed)
                            changes.callback(setattr, module, name, value)
            decoder = model.decoder
            changes.enter_context(patch.object(decoder.decoder, 'project',
                                               decoder.decoder.project.to(example.device)))
            with torch.autocast('cuda', dtype=torch.float16, cache_enabled=False):
                rope = backbone.vit.rope
                embedding = rope.get_embed((40, 40))
                changes.enter_context(patch.object(rope, 'get_embed', lambda shape=None: embedding))
                if decoder.eval_spatial_size is None:
                    shapes = [(640 // stride, 640 // stride) for stride in decoder.feat_strides]
                    anchors = decoder._generate_anchors(shapes, device=example.device)
                    changes.enter_context(patch.object(decoder, '_generate_anchors',
                                                       lambda *args, **kwargs: anchors))
                # Retain every constant whose device storage is referenced by the graph.
                self.constants = (embedding, decoder.decoder.project,
                                  anchors if decoder.eval_spatial_size is None else None)
                warm = torch.cuda.Stream(device=example.device)
                warm.wait_stream(self.stream)
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        model(self.input)
                self.stream.wait_stream(warm)
                with torch.cuda.graph(self.graph, stream=warm):
                    self.output = model(self.input)
                self.stream.wait_stream(warm)

    @torch.inference_mode()
    def __call__(self, images):
        if (images.shape != self.input.shape or images.device != self.input.device
                or images.dtype != self.input.dtype):
            raise ValueError('Input must match the captured batch shape, dtype and device')
        if torch.cuda.current_stream(images.device) != self.stream:
            raise ValueError('Call this runner on the CUDA stream used to construct it')
        self.input.copy_(images)
        self.graph.replay()
        return {key: self.output[key].clone() for key in ('pred_logits', 'pred_boxes')}
