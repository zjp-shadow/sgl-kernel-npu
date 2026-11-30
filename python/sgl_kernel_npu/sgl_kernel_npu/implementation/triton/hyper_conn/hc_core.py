"""HC mix/combine with BF16 Cube projections (FP32 accumulate) and Triton gates."""

from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@lru_cache(None)
def _vector_cores(device):
    # Cache immutable device metadata only, never tensor data or converted weights.
    properties = triton.runtime.driver.active.utils.get_device_properties(device)
    return max(1, int(properties["num_vectorcore"]))


def _grid(tensor, tasks):
    return (min(tasks, _vector_cores(tensor.device.index)),)


@triton.jit
def _silu_quarter_bf16(X, Y, TOTAL, BLOCK: tl.constexpr):
    for start in range(tl.program_id(0) * BLOCK, TOTAL, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32) * 0.25
        y = x * tl.sigmoid(x)
        tl.store(Y + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _mix(X, G, Y, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.arange(0, 4)
    for task in range(
        tl.program_id(0), ROWS * tl.cdiv(2560, BLOCK), tl.num_programs(0)
    ):
        row = (task // tl.cdiv(2560, BLOCK)).to(tl.int64)
        col = (task % tl.cdiv(2560, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        offset = row * 10240 + head[:, None] * 2560 + col[None, :]
        x = tl.load(X + offset, col[None, :] < 2560, other=0).to(tl.float32)
        logits = tl.load(G + offset, col[None, :] < 2560, other=0).to(tl.float32)
        y = tl.sum(x * tl.sigmoid(logits), 0) * 0.25
        tl.store(Y + row * 2560 + col, y, col < 2560)


@triton.jit
def _combine(B, R, G, Y, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.arange(0, 4)
    for task in range(
        tl.program_id(0), ROWS * tl.cdiv(2560, BLOCK), tl.num_programs(0)
    ):
        row = (task // tl.cdiv(2560, BLOCK)).to(tl.int64)
        col = (task % tl.cdiv(2560, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        logits = tl.load(G + row * 4 + head).to(tl.float32)
        gate = 2.0 * tl.sigmoid(logits * 0.25)
        block = tl.load(B + row * 2560 + col, col < 2560, other=0).to(tl.float32)
        offset = row * 10240 + head[:, None] * 2560 + col[None, :]
        residual = tl.load(R + offset, col[None, :] < 2560, other=0).to(tl.float32)
        y = tl.fma(block[None, :], gate[:, None], residual)
        tl.store(Y + offset, y, col[None, :] < 2560)


# Chunk rows to bound projection temporaries; the output still grows with R.
ROW_BLOCK = 4096
# With a preallocated full output, chunking begins to save combine scratch
# beyond two blocks. Use the same resource boundary for both operations.
DIRECT_ROWS = 2 * ROW_BLOCK


def _mix_project(x, down, up, out):
    hidden = F.linear(x, down)
    activated = torch.empty_like(hidden)
    total = hidden.numel()
    _silu_quarter_bf16[_grid(x, triton.cdiv(total, 1024))](
        hidden, activated, total, 1024, enable_fp_fusion=False
    )
    gates = F.linear(activated, up)
    _mix[_grid(x, x.shape[0] * 10)](
        x, gates, out, x.shape[0], 256, enable_fp_fusion=False
    )


def mix(x, down, up, hc, hs):
    # Native BF16 GEMMs accumulate in FP32 on Ascend Cube cores without casting
    # the [320, 10240] / [10240, 320] weights to FP32 on every invocation, and
    # still read live weights directly during graph replay.
    y = x.new_empty((x.shape[0], 2560))
    _mix_project(x, down, up, y)
    return y


def mix_chunked(x, down, up, hc, hs):
    out = x.new_empty((x.shape[0], hs))
    for start in range(0, x.shape[0], ROW_BLOCK):
        stop = min(start + ROW_BLOCK, x.shape[0])
        _mix_project(x[start:stop], down, up, out[start:stop])
    return out


def _combine_project(block, residual, normed, weight, out):
    gates = F.linear(normed, weight)
    _combine[_grid(residual, residual.shape[0] * 5)](
        block, residual, gates, out, residual.shape[0], 512, enable_fp_fusion=False
    )


def combine(block, residual, normed, weight, hc, hs):
    y = torch.empty_like(residual)
    _combine_project(block, residual, normed, weight, y)
    return y


def combine_chunked(block, residual, normed, weight, hc, hs):
    out = torch.empty_like(residual)
    for start in range(0, residual.shape[0], ROW_BLOCK):
        stop = min(start + ROW_BLOCK, residual.shape[0])
        _combine_project(
            block[start:stop],
            residual[start:stop],
            normed[start:stop],
            weight,
            out[start:stop],
        )
    return out
