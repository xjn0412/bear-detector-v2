"""FP32 local attention for the four-head Spatial S exchange (CUDA inference)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _window_attention(Q, K2, K3, V2, V3, Out,
                      KS2: tl.constexpr, KS3: tl.constexpr,
                      VS2: tl.constexpr, VS3: tl.constexpr,
                      BLEND: tl.constexpr):
    patch = tl.program_id(0)
    batch = tl.program_id(1)
    cell = tl.arange(0, 32)
    lane = tl.arange(0, 128)
    # Four groups of 24 channels, padded to 32 lanes for warp reductions.
    ch = (lane // 32) * 24 + lane % 32
    real = lane % 32 < 24
    query = tl.load(Q + (batch * 1600 + patch) * 96 + ch, real, 0.)
    y2 = (patch // 40) * 4 + cell // 4
    x2 = (patch % 40) * 4 + cell % 4
    y3 = (patch // 40) * 2 + (cell % 4) // 2
    x3 = (patch % 40) * 2 + cell % 2
    m2 = (cell[:, None] < 16) & real[None, :]
    m3 = (cell[:, None] >= 16) & (cell[:, None] < 20) & real[None, :]
    k2 = tl.load(K2 + batch*KS2[0] + ch[None,:]*KS2[1] + y2[:,None]*KS2[2] + x2[:,None]*KS2[3], m2, 0.)
    k3 = tl.load(K3 + batch*KS3[0] + ch[None,:]*KS3[1] + y3[:,None]*KS3[2] + x3[:,None]*KS3[3], m3, 0.)
    products = (k2 + k3) * query[None, :]
    if BLEND < 1.:
        logits = tl.sum(products, 1) * (96. ** -0.5)
        logits = tl.where(cell < 20, logits, -float('inf'))
        p = tl.exp(logits - tl.max(logits, 0))
        joint = p / tl.sum(p, 0)
    if BLEND > 0.:
        logits4 = tl.sum(tl.reshape(products, (32, 4, 32)), 2) * (24. ** -0.5)
        logits4 = tl.where(cell[:,None] < 20, logits4, -float('inf'))
        p4 = tl.exp(logits4 - tl.max(logits4, 0)[None,:])
        independent = p4 / tl.sum(p4, 0)[None,:]
    v2 = tl.load(V2 + batch*VS2[0] + ch[None,:]*VS2[1] + y2[:,None]*VS2[2] + x2[:,None]*VS2[3], m2, 0.)
    v3 = tl.load(V3 + batch*VS3[0] + ch[None,:]*VS3[1] + y3[:,None]*VS3[2] + x3[:,None]*VS3[3], m3, 0.)
    values = v2 + v3
    if BLEND < 1.:
        out_joint = tl.sum(values * joint[:,None], 0)
    if BLEND > 0.:
        weighted = tl.reshape(values, (32, 4, 32)) * independent[:,:,None]
        out_heads = tl.reshape(tl.sum(weighted, 0), (128,))
    if BLEND == 0.:
        out = out_joint
    elif BLEND == 1.:
        out = out_heads
    else:
        out = out_joint + BLEND * (out_heads - out_joint)
    tl.store(Out + (batch * 1600 + patch) * 96 + ch, out, real)


def window_attention(query, keys, values, blend):
    """Read native NCHW or channels-last feature strides without packing windows."""
    batch = query.shape[0]
    if query.shape != (batch, 1600, 1, 96) or not 0 <= blend <= 1:
        raise ValueError('Expected Spatial S 40x40 queries and blend in [0, 1]')
    for maps in (keys, values):
        for feature, resolution in zip(maps, (160, 80), strict=True):
            if feature.shape != (batch, 96, resolution, resolution):
                raise ValueError('Unexpected Spatial S exchange feature shape')
    q = query.contiguous()
    out = torch.empty_like(q).view(batch, 1600, 96)
    k2, k3 = keys
    v2, v3 = values
    with torch.cuda.device(q.device):
        _window_attention[(1600, batch)](q, k2, k3, v2, v3, out,
            k2.stride(), k3.stride(), v2.stride(), v3.stride(), blend, num_warps=4)
    return out
