"""Experimental FP16-weight inference for the verified exchange-off Spatial S at 640."""
from types import MethodType

import torch

from backbone_v2 import FourScaleTransformer, SafeProjection
from engine.deim.deim_decoder import DEIMTransformer


def make_half_core(model):
    """Convert a private, deployed model instance. Rebuild after changing weights."""
    if (model.training or model.backbone.exchange_enabled
            or model.backbone.vit.embed_dim != 384
            or not isinstance(model.decoder, FourScaleTransformer)
            or not hasattr(model.decoder.decoder, 'project')):
        raise ValueError('Expected a deployed exchange-off spatial detector')
    model = model.cuda().half()
    model.backbone.head_blend = model.backbone.head_blend.cpu()
    rope = model.backbone.vit.rope
    pos = rope.get_embed((40, 40))
    rope.get_embed = lambda shape=None: pos
    for mod in model.modules():
        if isinstance(mod, SafeProjection):
            mod.forward = MethodType(torch.nn.Sequential.forward, mod)
    decoder = model.decoder
    for layer in decoder.decoder.layers:
        layer._bear_v2 = True
    decoder.forward = MethodType(DEIMTransformer.forward, decoder)
    decoder.decoder.project = decoder.decoder.project.cuda().half()
    # Some COCO configs specify reg_scale as an integer. Module.half() leaves
    # integer tensors unchanged; division then promotes the sampling grid.
    decoder.reg_scale = torch.nn.Parameter(decoder.reg_scale.half(), requires_grad=False)
    if decoder.eval_spatial_size is None:
        shapes = [(640 // stride, 640 // stride) for stride in decoder.feat_strides]
        anchors, mask = decoder._generate_anchors(shapes, device=decoder.reg_scale.device)
        fixed = anchors.half(), mask
        decoder._generate_anchors = lambda *args, **kwargs: fixed
    return model


def half_backend(model, postprocessor, use_graph):
    model = make_half_core(model)
    post = postprocessor.cuda().deploy()
    device = next(model.parameters()).device
    owner_stream = torch.cuda.current_stream(device)
    graph = None
    fixed = None
    outputs = None

    @torch.inference_mode()
    def forward(images, sizes):
        nonlocal graph, fixed, outputs
        if (images.device != device or images.dtype != torch.float32
                or images.shape[1:] != (3, 640, 640) or images.shape[0] < 1
                or sizes.device != device or sizes.shape != (images.shape[0], 2)):
            raise ValueError('Expected a resident FP32 Bx3x640x640 batch and Bx2 sizes')
        if use_graph and torch.cuda.current_stream(device) != owner_stream:
            raise ValueError('Use the CUDA stream that created this inference backend')
        if not use_graph:
            return tuple(post(model(images.half()), sizes))
        if fixed is None or fixed.shape != images.shape:
            fixed = torch.empty_like(images)
            fixed.copy_(images)
            stream = torch.cuda.Stream(device=images.device)
            stream.wait_stream(torch.cuda.current_stream(images.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    model(fixed.half())
            torch.cuda.current_stream(images.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = model(fixed.half())
        fixed.copy_(images)
        graph.replay()
        return tuple(post({k: outputs[k].clone() for k in ('pred_logits', 'pred_boxes')}, sizes))

    forward.precision_report = dict(selected='fp16-weights', graph=use_graph,
                                    rms_norm_statistics='fp32', boxes='fp16')
    return forward
