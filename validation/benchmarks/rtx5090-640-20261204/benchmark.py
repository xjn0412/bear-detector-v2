"""Compare native deployed detectors on one idle CUDA GPU at 640 pixels."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def capture(forward, x):
    graph = torch.cuda.CUDAGraph()
    fixed = x.clone()
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(4):
            forward(fixed)
    torch.cuda.current_stream().wait_stream(warm)
    with torch.cuda.graph(graph, stream=warm):
        outputs = forward(fixed)

    def replay(images):
        fixed.copy_(images)
        graph.replay()
        return tuple(t.clone() for t in outputs)
    return replay


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['family', 'checkpoint', 'image', 'output']:
        p.add_argument('--' + name, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--config')
    p.add_argument('--batch', required=True, type=int)
    p.add_argument('--tf32', action='store_true', help='Allow TensorFloat-32 matmul and convolution in this inference process')
    p.add_argument('--half-off', action='store_true', help='Test FP16-weight exchange-off Bear inference')
    a = p.parse_args()
    if a.half_off and a.family != 'bear':
        p.error('--half-off requires a Bear exchange-off model')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = a.tf32
    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    torch.backends.mha.set_fastpath_enabled(False)
    sys.path.insert(0, str(a.source.resolve()))
    with Image.open(a.image) as im:
        rgb = im.convert('RGB').resize((640, 640), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div(255)
    if a.family == 'bear':
        x = (x - torch.tensor([.485,.456,.406])[:,None,None]) / torch.tensor([.229,.224,.225])[:,None,None]
    x = x.repeat(a.batch,1,1,1).contiguous().cuda()
    sizes = torch.full((a.batch,2),640,device='cuda',dtype=torch.long)
    if a.family == 'bear':
        sys.path.insert(0,str(a.source.resolve()/'tools'))
        from common import load_model
        from cuda_graph_inference import SpatialCudaGraph
        cfg, model = load_model(a.config,a.checkpoint,deploy=True)
        model = model.cuda().eval()
        model.decoder.decoder.project = model.decoder.decoder.project.cuda()
        post = cfg.postprocessor.deploy().cuda().eval()
        def eager(z):
            with torch.autocast('cuda',dtype=torch.float16):
                return tuple(post(model(z),sizes))
        def make_graph():
            runner = SpatialCudaGraph(model,x)
            def forward(z):
                return tuple(post(runner(z),sizes))
            return forward
        if a.half_off:
            from spatial_off_fp16 import half_backend
            import copy
            eager_impl = half_backend(copy.deepcopy(model),cfg.postprocessor,False)
            graph_impl = half_backend(model,cfg.postprocessor,True)
            eager = lambda z: eager_impl(z,sizes)
            make_graph = lambda: (lambda z: graph_impl(z,sizes))
    elif a.family == 'rtv4':
        from engine.core import YAMLConfig
        cfg = YAMLConfig(a.config)
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        model = cfg.model
        ck = torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['ema']['module'] if 'ema' in ck else ck['model'],strict=True)
        del ck
        model = model.deploy().cuda().eval()
        # Upstream caches fixed positional embeddings as plain CPU attributes.
        for index in model.encoder.use_encoder_idx:
            name = f'pos_embed{index}'
            setattr(model.encoder, name, getattr(model.encoder, name).cuda())
        post = cfg.postprocessor.deploy().cuda().eval()
        def eager(z):
            with torch.autocast('cuda',dtype=torch.float16):
                return tuple(post(model(z),sizes))
        def make_graph():
            return capture(eager,x)
    else:
        from ultralytics import YOLO
        model = YOLO(a.checkpoint).model.eval().fuse(verbose=False).cuda()
        model.model[-1].export = True
        def eager(z):
            with torch.autocast('cuda',dtype=torch.float16):
                return (model(z),)
        def make_graph():
            return capture(eager,x)
    report = dict(family=a.family,tf32=a.tf32,half_off=a.half_off,config=Path(a.config).name if a.config else None,checkpoint=Path(a.checkpoint).name,
                  checkpoint_sha256=digest(a.checkpoint),image_sha256=digest(a.image),batch=a.batch,
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                  warmup=15,iterations=30,rounds=3,results={})
    alt = x.flip(-1).contiguous()
    refs = [eager(z) for z in (x,alt)]
    for label in ['eager','graph']:
        forward = eager if label=='eager' else make_graph()
        for z,ref in zip((x,alt),refs):
            pred = forward(z)
            for value,expected in zip(pred,ref,strict=True):
                assert torch.isfinite(value).all(), 'nonfinite predictions'
                torch.testing.assert_close(value,expected,rtol=2e-3,atol=2e-3)
        for _ in range(report['warmup']):
            forward(x)
        torch.cuda.synchronize()
        samples = []
        round_means = []
        for _ in range(report['rounds']):
            pairs = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(report['iterations'])]
            for start,end in pairs:
                start.record()
                out = forward(x)
                end.record()
            torch.cuda.synchronize()
            times = [s.elapsed_time(e) for s,e in pairs]
            round_means.append(statistics.mean(times))
            samples.extend(times)
        mean = statistics.mean(samples)
        report['results'][label] = dict(mean_ms=mean,p50_ms=statistics.median(samples),
                p95_ms=float(np.percentile(samples,95)),images_s=1000*a.batch/mean,round_mean_ms=round_means)
        Path(a.output).write_text(json.dumps(report,indent=2)+'\n')
        print(label,mean,1000*a.batch/mean,flush=True)


if __name__ == '__main__':
    main()
