"""Memory-sane replacement for the reference `masked_sdpa` (used when xFormers is unavailable, as on
sm_120). The reference builds one dense block-diagonal mask over *all* tokens ([M, M], 5.8 GB for 38k
voxels) and runs dense attention over it; fine-ish for inference, impossible with gradients. Here each
sequence (window) is padded to the longest one and attention is batched with a key-padding mask, which
gives the same result with O(sum L_i * L_max) memory. Patched in at runtime; the reference files are
not modified.
"""

import torch
import torch.nn.functional as F


def _pad(x, lens):
    """x: (M, H, C) concatenated sequences -> (B, L, H, C) padded, (B, L) validity."""
    dev = x.device
    lens_t = torch.as_tensor(lens, device=dev)
    starts = torch.cumsum(lens_t, 0) - lens_t
    L = int(lens_t.max())
    ar = torch.arange(L, device=dev)
    valid = ar[None] < lens_t[:, None]
    idx = (starts[:, None] + ar[None]).clamp(max=x.shape[0] - 1)
    return x[idx], valid


def padded_sdpa(q, k, v, q_seqlen, kv_seqlen, max_batch_elems=2 ** 28):
    """Same signature / result as the reference masked_sdpa: q, k, v (1, M, H, C) -> (M, H, C)."""
    q, k, v = q[0], k[0], v[0]
    Q, qvalid = _pad(q, q_seqlen)
    K, kvalid = _pad(k, kv_seqlen)
    V, _ = _pad(v, kv_seqlen)
    B, Lq, H, C = Q.shape
    Lk = K.shape[1]
    step = max(1, max_batch_elems // max(1, H * Lq * Lk))  # bound the per-call attention size
    outs = []
    for s in range(0, B, step):
        sl = slice(s, s + step)
        mask = kvalid[sl, None, None, :]  # True = attend
        o = F.scaled_dot_product_attention(Q[sl].transpose(1, 2), K[sl].transpose(1, 2), V[sl].transpose(1, 2),
                                           attn_mask=mask)
        outs.append(o.transpose(1, 2))
    out = torch.cat(outs)  # (B, Lq, H, C)
    return out[qvalid]


def patch_reference():
    from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention import (full_attn, serialized_attn,
                                                                                windowed_attn)
    for mod in (full_attn, serialized_attn, windowed_attn):
        if hasattr(mod, "masked_sdpa"):
            mod.masked_sdpa = padded_sdpa
