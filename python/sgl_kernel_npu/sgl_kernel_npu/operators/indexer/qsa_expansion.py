"""Public operators for the QSA/PLE/HC model contracts."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_expand_qsa_blocks_triton_fn = None
_expand_qsa_blocks_torch_fn = None

import torch as _torch


def _expand_qsa_blocks_arch22(blocks, positions, lengths, ratio, topk):
    r = blocks.shape[0]
    out_w = topk + ratio - 1
    if r == 0:
        return _torch.empty((0, out_w), dtype=_torch.int32, device=blocks.device)
    dev = blocks.device
    b32 = blocks.to(_torch.int32)
    p32 = positions.to(_torch.int32)
    l32 = lengths.to(_torch.int32)
    offs = _torch.arange(ratio, device=dev, dtype=_torch.int32)
    exp = (b32.unsqueeze(-1) * ratio + offs).reshape(r, -1)[:, :topk]
    blk_ok = (b32 >= 0).unsqueeze(-1).expand(-1, -1, ratio).reshape(r, -1)[:, :topk]
    valid_exp = blk_ok & (exp >= 0) & (exp < l32.unsqueeze(1))
    exp = _torch.where(valid_exp, exp, _torch.full_like(exp, -1))
    start = ((p32 + 1) // ratio) * ratio
    count = (p32 + 1) - start
    j = _torch.arange(ratio - 1, device=dev, dtype=_torch.int32).unsqueeze(0)
    tail = start.unsqueeze(1) + j
    valid_tail = (j < count.unsqueeze(1)) & (tail < l32.unsqueeze(1))
    tail = _torch.where(valid_tail, tail, _torch.full_like(tail, -1))
    combined = _torch.cat([exp, tail], dim=1)
    is_pad = (combined < 0).to(_torch.float32)
    order = _torch.argsort(is_pad, dim=1, stable=True)
    return combined.gather(1, order).to(_torch.int32).contiguous()



@register_impl(
    "indexer.expand_qsa_blocks",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "indexer.expand_qsa_blocks",
    "triton",
    supported_generations={Generation.ARCH35},
)
def _expand_qsa_blocks_triton(blocks, positions, lengths, ratio, topk):
    global _expand_qsa_blocks_triton_fn
    if _expand_qsa_blocks_triton_fn is None:
        from ...implementation.triton.indexer.qsa_expansion import expand_blocks

        _expand_qsa_blocks_triton_fn = expand_blocks
    return _expand_qsa_blocks_triton_fn(blocks, positions, lengths, ratio, topk)


@register_impl(
    "indexer.expand_qsa_blocks",
    "auto",
    supported_generations={Generation.ARCH22},
)
def _expand_qsa_blocks_arch22_impl(blocks, positions, lengths, ratio, topk):
    return _expand_qsa_blocks_arch22(blocks, positions, lengths, ratio, topk)


@register_impl(
    "indexer.expand_qsa_blocks",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _expand_qsa_blocks_torch(blocks, positions, lengths, ratio, topk):
    global _expand_qsa_blocks_torch_fn
    if _expand_qsa_blocks_torch_fn is None:
        from ...implementation.torch_native.indexer.qsa_expansion import expand_blocks

        _expand_qsa_blocks_torch_fn = expand_blocks
    return _expand_qsa_blocks_torch_fn(blocks, positions, lengths, ratio, topk)


@register_operator("indexer.expand_qsa_blocks")
def expand_qsa_blocks(blocks, positions, lengths, ratio, topk, *, impl="auto"):
    """Expand selected complete blocks and append the current partial block.

    blocks is int32/int64 [R,K]; positions and lengths are int32/int64 [R]
    on the same NPU. Strided views are allowed. K is 512 or 2048; ratio is
    an integer >= 2, and integer topk equals K * ratio. Valid block IDs
    form a prefix followed by -1, and each block must end by both the query
    position and sequence length. Return contiguous int32 [R,topk+ratio-1]
    with valid block tokens, tail tokens, then -1 padding. Inputs are unchanged.
    impl defaults to auto, selecting the Triton/native hybrid.

    torch_native is an independent accuracy reference for use outside graph
    capture; it is never selected automatically after a failure.
    """
    return get_impl_by_name("indexer.expand_qsa_blocks", impl)(
        blocks, positions, lengths, ratio, topk
    )
