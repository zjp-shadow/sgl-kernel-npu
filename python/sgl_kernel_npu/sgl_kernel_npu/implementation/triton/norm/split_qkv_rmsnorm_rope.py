import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
    get_device_properties,
)

from .norm_utils import validate_split_qkv, validate_split_qkvgate


@triton.jit
def split_qkv_rmsnorm_rope_kernel(
    input_ptr,
    sin_ptr,
    cos_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    q_bias_ptr,
    k_weight_ptr,
    k_bias_ptr,
    batch_size,
    q_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    eps: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
    BIAS: tl.constexpr,
    NORMS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    PASS_DIM: tl.constexpr,
    DO_PARTIAL: tl.constexpr,
    DO_HALF: tl.constexpr,
):
    row_pid = tl.program_id(0)
    col_pid = tl.program_id(1)
    row_step = tl.num_programs(0)
    # q
    if NORMS:
        weight_values = tl.load(q_weight_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32)
    if BIAS:
        bias_values = tl.load(q_bias_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32)
    input_offset = row_pid * total_hidden_size
    output_offset = row_pid * q_hidden_size
    input_offset_step = row_step * total_hidden_size
    output_offset_step = row_step * q_hidden_size
    for row_idx in tl.range(row_pid, batch_size, row_step):
        col_indices = col_pid * Q_BLOCK_SIZE + tl.arange(0, Q_BLOCK_SIZE)
        valid_mask = col_indices < q_hidden_size
        input_values = (
            tl.load(input_ptr + input_offset + col_indices, mask=valid_mask, other=0.0)
            .to(tl.float32)
            .reshape(Q_BLOCK_SIZE // HEAD_DIM, HEAD_DIM)
        )
        if NORMS:
            squares = input_values * input_values
            variances = tl.sum(squares, axis=1) / HEAD_DIM
            reciprocal_std = (1 / tl.sqrt(variances + eps)).reshape(
                Q_BLOCK_SIZE // HEAD_DIM, 1
            )
            normalized_values = (
                input_values * reciprocal_std
            )  # (Q_BLOCK_SIZE//HEAD_DIM, HEAD_DIM)
            if BIAS:
                normalized_values = normalized_values * weight_values + bias_values
            else:
                normalized_values = normalized_values * weight_values
        else:
            normalized_values = input_values

        # rope
        sc_offsets = row_idx * ROPE_DIM + tl.arange(0, ROPE_DIM)
        sin = (tl.load(sin_ptr + sc_offsets)).to(tl.float32).reshape(1, ROPE_DIM)
        cos = (tl.load(cos_ptr + sc_offsets)).to(tl.float32).reshape(1, ROPE_DIM)
        if not DO_HALF:
            sin_half = al.extract_slice(
                sin, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 1)
            )
            cos_half = al.extract_slice(
                cos, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 1)
            )
            sin = tl.zeros((1, ROPE_DIM), dtype=tl.float32)
            sin = al.insert_slice(
                sin, sin_half, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 2)
            )
            sin = al.insert_slice(
                sin, sin_half, offsets=(0, 1), sizes=(1, HALF_ROPE_DIM), strides=(1, 2)
            )

            cos = tl.zeros((1, ROPE_DIM), dtype=tl.float32)
            cos = al.insert_slice(
                cos, cos_half, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 2)
            )
            cos = al.insert_slice(
                cos, cos_half, offsets=(0, 1), sizes=(1, HALF_ROPE_DIM), strides=(1, 2)
            )
        if DO_PARTIAL:
            rot_x = al.extract_slice(
                normalized_values,
                offsets=(0, 0),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, ROPE_DIM),
                strides=(1, 1),
            )
            pass_x = al.extract_slice(
                normalized_values,
                offsets=(0, ROPE_DIM),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, PASS_DIM),
                strides=(1, 1),
            )
        else:
            rot_x = normalized_values
        if DO_HALF:
            x1 = al.extract_slice(
                rot_x,
                offsets=(0, 0),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            x2 = al.extract_slice(
                rot_x,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 1),
            )
        else:
            x1 = al.extract_slice(
                rot_x,
                offsets=(0, 0),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            x2 = al.extract_slice(
                rot_x,
                offsets=(0, 1),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 2),
            )
        cat_x = tl.zeros((Q_BLOCK_SIZE // HEAD_DIM, ROPE_DIM), dtype=tl.float32)
        if DO_HALF:
            cat_x = al.insert_slice(
                cat_x,
                -x2,
                offsets=(0, 0),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            cat_x = al.insert_slice(
                cat_x,
                x1,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 1),
            )
        else:
            cat_x = al.insert_slice(
                cat_x,
                -x2,
                offsets=(0, 0),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            cat_x = al.insert_slice(
                cat_x,
                x1,
                offsets=(0, 1),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 2),
            )
        roped_q = cat_x * sin + rot_x * cos
        if DO_PARTIAL:
            normalized_values = al.insert_slice(
                normalized_values,
                roped_q,
                offsets=(0, 0),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, ROPE_DIM),
                strides=(1, 1),
            )
            normalized_values = al.insert_slice(
                normalized_values,
                pass_x,
                offsets=(0, ROPE_DIM),
                sizes=(Q_BLOCK_SIZE // HEAD_DIM, PASS_DIM),
                strides=(1, 1),
            )
        else:
            normalized_values = roped_q
        # store
        tl.store(
            q_ptr + output_offset + col_indices,
            normalized_values.reshape(Q_BLOCK_SIZE).to(q_ptr.dtype.element_ty),
            mask=valid_mask,
        )
        input_offset += input_offset_step
        output_offset += output_offset_step

    # k
    if NORMS:
        weight_values = tl.load(k_weight_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32)
    if BIAS:
        bias_values = tl.load(k_bias_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32)
    input_offset = row_pid * total_hidden_size + q_hidden_size
    output_offset = row_pid * kv_hidden_size
    output_offset_step = row_step * kv_hidden_size
    for row_idx in tl.range(row_pid, batch_size, row_step):
        col_indices = col_pid * KV_BLOCK_SIZE + tl.arange(0, KV_BLOCK_SIZE)
        valid_mask = col_indices < kv_hidden_size
        input_values = (
            tl.load(input_ptr + input_offset + col_indices, mask=valid_mask, other=0.0)
            .to(tl.float32)
            .reshape(KV_BLOCK_SIZE // HEAD_DIM, HEAD_DIM)
        )
        if NORMS:
            squares = input_values * input_values
            variances = tl.sum(squares, axis=1) / HEAD_DIM
            reciprocal_std = (1 / tl.sqrt(variances + eps)).reshape(
                KV_BLOCK_SIZE // HEAD_DIM, 1
            )
            normalized_values = (
                input_values * reciprocal_std
            )  # (KV_BLOCK_SIZE/HEAD_DIM, HEAD_DIM)
            if BIAS:
                normalized_values = normalized_values * weight_values + bias_values
            else:
                normalized_values = normalized_values * weight_values
        else:
            normalized_values = input_values

        # # rope
        sc_offsets = row_idx * ROPE_DIM + tl.arange(0, ROPE_DIM)
        sin = (tl.load(sin_ptr + sc_offsets)).to(tl.float32).reshape(1, ROPE_DIM)
        cos = (tl.load(cos_ptr + sc_offsets)).to(tl.float32).reshape(1, ROPE_DIM)

        if not DO_HALF:
            sin_half = al.extract_slice(
                sin, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 1)
            )
            cos_half = al.extract_slice(
                cos, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 1)
            )
            sin = tl.zeros((1, ROPE_DIM), dtype=tl.float32)
            sin = al.insert_slice(
                sin, sin_half, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 2)
            )
            sin = al.insert_slice(
                sin, sin_half, offsets=(0, 1), sizes=(1, HALF_ROPE_DIM), strides=(1, 2)
            )

            cos = tl.zeros((1, ROPE_DIM), dtype=tl.float32)
            cos = al.insert_slice(
                cos, cos_half, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 2)
            )
            cos = al.insert_slice(
                cos, cos_half, offsets=(0, 1), sizes=(1, HALF_ROPE_DIM), strides=(1, 2)
            )

        if DO_PARTIAL:
            rot_x = al.extract_slice(
                normalized_values,
                offsets=(0, 0),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, ROPE_DIM),
                strides=(1, 1),
            )
            pass_x = al.extract_slice(
                normalized_values,
                offsets=(0, ROPE_DIM),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, PASS_DIM),
                strides=(1, 1),
            )
        else:
            rot_x = normalized_values
        if DO_HALF:
            x1 = al.extract_slice(
                rot_x,
                offsets=(0, 0),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            x2 = al.extract_slice(
                rot_x,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 1),
            )
        else:
            x1 = al.extract_slice(
                rot_x,
                offsets=(0, 0),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            x2 = al.extract_slice(
                rot_x,
                offsets=(0, 1),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 2),
            )
        cat_x = tl.zeros((KV_BLOCK_SIZE // HEAD_DIM, ROPE_DIM), dtype=tl.float32)
        if DO_HALF:
            cat_x = al.insert_slice(
                cat_x,
                -x2,
                offsets=(0, 0),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            cat_x = al.insert_slice(
                cat_x,
                x1,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 1),
            )
        else:
            cat_x = al.insert_slice(
                cat_x,
                -x2,
                offsets=(0, 0),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            cat_x = al.insert_slice(
                cat_x,
                x1,
                offsets=(0, 1),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
                strides=(1, 2),
            )
        roped_k = cat_x * sin + rot_x * cos
        if DO_PARTIAL:
            normalized_values = al.insert_slice(
                normalized_values,
                roped_k,
                offsets=(0, 0),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, ROPE_DIM),
                strides=(1, 1),
            )
            normalized_values = al.insert_slice(
                normalized_values,
                pass_x,
                offsets=(0, ROPE_DIM),
                sizes=(KV_BLOCK_SIZE // HEAD_DIM, PASS_DIM),
                strides=(1, 1),
            )
        else:
            normalized_values = roped_k

        # store
        tl.store(
            k_ptr + output_offset + col_indices,
            normalized_values.reshape(KV_BLOCK_SIZE).to(k_ptr.dtype.element_ty),
            mask=valid_mask,
        )
        input_offset += input_offset_step
        output_offset += output_offset_step

    # v
    input_offset = row_pid * total_hidden_size + q_hidden_size + kv_hidden_size
    output_offset = row_pid * kv_hidden_size
    for _ in tl.range(row_pid, batch_size, row_step):
        col_indices = col_pid * KV_BLOCK_SIZE + tl.arange(0, KV_BLOCK_SIZE)
        valid_mask = col_indices < kv_hidden_size
        input_values = tl.load(
            input_ptr + input_offset + col_indices, mask=valid_mask, other=0.0
        )
        tl.store(v_ptr + output_offset + col_indices, input_values, mask=valid_mask)
        input_offset += input_offset_step
        output_offset += output_offset_step


kernels = {}


def _choose_t_blk(batch_size: int, nkv: int, num_vectorcore: int) -> int:
    for tb in (8, 4, 2):
        if triton.cdiv(batch_size, tb) * nkv >= num_vectorcore:
            return tb
    return 1


@triton.jit(do_not_specialize=["T"])
def _split_qkv_rmsnorm_rope_fast_kernel(
    IN_ptr,
    SIN_ptr,
    COS_ptr,
    Q_ptr,
    K_ptr,
    V_ptr,
    QW_ptr,
    QB_ptr,
    KW_ptr,
    KB_ptr,
    T,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    PASS_DIM_BLK: tl.constexpr,
    HAS_PASS: tl.constexpr,
    NORMS: tl.constexpr,
    BIAS: tl.constexpr,
    EPS: tl.constexpr,
    T_BLK: tl.constexpr,
):
    """Single-pass 2D-vectorized split QKV + RMSNorm + NeoX RoPE without UB slice ops."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    GQA: tl.constexpr = NQ // NKV
    Q_DIM: tl.constexpr = NQ * HEAD_DIM
    KV_DIM: tl.constexpr = NKV * HEAD_DIM
    TOTAL_DIM: tl.constexpr = Q_DIM + 2 * KV_DIM

    offs_t = tl.arange(0, T_BLK)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_hr = tl.arange(0, HALF_ROPE)
    if HAS_PASS:
        offs_pass = ROPE_DIM + tl.arange(0, PASS_DIM_BLK)

    if NORMS:
        qw_r0 = tl.load(QW_ptr + offs_hr).to(tl.float32)[None, :]
        qw_r1 = tl.load(QW_ptr + HALF_ROPE + offs_hr).to(tl.float32)[None, :]
        kw_r0 = tl.load(KW_ptr + offs_hr).to(tl.float32)[None, :]
        kw_r1 = tl.load(KW_ptr + HALF_ROPE + offs_hr).to(tl.float32)[None, :]
        if HAS_PASS:
            qw_p = tl.load(QW_ptr + offs_pass).to(tl.float32)[None, :]
            kw_p = tl.load(KW_ptr + offs_pass).to(tl.float32)[None, :]
        if BIAS:
            qb_r0 = tl.load(QB_ptr + offs_hr).to(tl.float32)[None, :]
            qb_r1 = tl.load(QB_ptr + HALF_ROPE + offs_hr).to(tl.float32)[None, :]
            kb_r0 = tl.load(KB_ptr + offs_hr).to(tl.float32)[None, :]
            kb_r1 = tl.load(KB_ptr + HALF_ROPE + offs_hr).to(tl.float32)[None, :]
            if HAS_PASS:
                qb_p = tl.load(QB_ptr + offs_pass).to(tl.float32)[None, :]
                kb_p = tl.load(KB_ptr + offs_pass).to(tl.float32)[None, :]

    n_tb = (T + T_BLK - 1) // T_BLK
    total_tasks = n_tb * NKV
    for task in range(pid, total_tasks, n_progs):
        tb = task // NKV
        kv_h = task - tb * NKV
        rows = tb * T_BLK + offs_t
        m_t = rows < T
        m_td = m_t[:, None]

        sin0 = tl.load(
            SIN_ptr + rows[:, None] * ROPE_DIM + offs_hr[None, :],
            mask=m_td,
            other=0.0,
        ).to(tl.float32)
        sin1 = tl.load(
            SIN_ptr + rows[:, None] * ROPE_DIM + HALF_ROPE + offs_hr[None, :],
            mask=m_td,
            other=0.0,
        ).to(tl.float32)
        cos0 = tl.load(
            COS_ptr + rows[:, None] * ROPE_DIM + offs_hr[None, :],
            mask=m_td,
            other=0.0,
        ).to(tl.float32)
        cos1 = tl.load(
            COS_ptr + rows[:, None] * ROPE_DIM + HALF_ROPE + offs_hr[None, :],
            mask=m_td,
            other=0.0,
        ).to(tl.float32)

        in_base = rows[:, None] * TOTAL_DIM
        q_out_base = rows[:, None] * Q_DIM
        kv_out_base = rows[:, None] * KV_DIM

        for g in range(GQA):
            h = kv_h * GQA + g
            q_in = IN_ptr + in_base + h * HEAD_DIM
            q_out = Q_ptr + q_out_base + h * HEAD_DIM

            x1 = tl.load(q_in + offs_hr[None, :], mask=m_td, other=0.0).to(tl.float32)
            x2 = tl.load(q_in + HALF_ROPE + offs_hr[None, :], mask=m_td, other=0.0).to(
                tl.float32
            )
            if HAS_PASS:
                xp = tl.load(q_in + offs_pass[None, :], mask=m_td, other=0.0).to(
                    tl.float32
                )
            if NORMS:
                sq = tl.sum(x1 * x1, axis=1, keep_dims=True) + tl.sum(
                    x2 * x2, axis=1, keep_dims=True
                )
                if HAS_PASS:
                    sq = sq + tl.sum(xp * xp, axis=1, keep_dims=True)
                rstd = tl.rsqrt(sq * (1.0 / HEAD_DIM) + EPS)
                nx1 = x1 * rstd * qw_r0
                nx2 = x2 * rstd * qw_r1
                if BIAS:
                    nx1 = nx1 + qb_r0
                    nx2 = nx2 + qb_r1
                if HAS_PASS:
                    nxp = xp * rstd * qw_p
                    if BIAS:
                        nxp = nxp + qb_p
            else:
                nx1 = x1
                nx2 = x2
                if HAS_PASS:
                    nxp = xp
            tl.store(
                q_out + offs_hr[None, :],
                (nx1 * cos0 - nx2 * sin0).to(Q_ptr.dtype.element_ty),
                mask=m_td,
            )
            tl.store(
                q_out + HALF_ROPE + offs_hr[None, :],
                (nx2 * cos1 + nx1 * sin1).to(Q_ptr.dtype.element_ty),
                mask=m_td,
            )
            if HAS_PASS:
                tl.store(
                    q_out + offs_pass[None, :],
                    nxp.to(Q_ptr.dtype.element_ty),
                    mask=m_td,
                )

        k_in = IN_ptr + in_base + Q_DIM + kv_h * HEAD_DIM
        k_out = K_ptr + kv_out_base + kv_h * HEAD_DIM
        kx1 = tl.load(k_in + offs_hr[None, :], mask=m_td, other=0.0).to(tl.float32)
        kx2 = tl.load(k_in + HALF_ROPE + offs_hr[None, :], mask=m_td, other=0.0).to(
            tl.float32
        )
        if HAS_PASS:
            kxp = tl.load(k_in + offs_pass[None, :], mask=m_td, other=0.0).to(
                tl.float32
            )
        if NORMS:
            ksq = tl.sum(kx1 * kx1, axis=1, keep_dims=True) + tl.sum(
                kx2 * kx2, axis=1, keep_dims=True
            )
            if HAS_PASS:
                ksq = ksq + tl.sum(kxp * kxp, axis=1, keep_dims=True)
            krstd = tl.rsqrt(ksq * (1.0 / HEAD_DIM) + EPS)
            nkx1 = kx1 * krstd * kw_r0
            nkx2 = kx2 * krstd * kw_r1
            if BIAS:
                nkx1 = nkx1 + kb_r0
                nkx2 = nkx2 + kb_r1
            if HAS_PASS:
                nkxp = kxp * krstd * kw_p
                if BIAS:
                    nkxp = nkxp + kb_p
        else:
            nkx1 = kx1
            nkx2 = kx2
            if HAS_PASS:
                nkxp = kxp
        tl.store(
            k_out + offs_hr[None, :],
            (nkx1 * cos0 - nkx2 * sin0).to(K_ptr.dtype.element_ty),
            mask=m_td,
        )
        tl.store(
            k_out + HALF_ROPE + offs_hr[None, :],
            (nkx2 * cos1 + nkx1 * sin1).to(K_ptr.dtype.element_ty),
            mask=m_td,
        )
        if HAS_PASS:
            tl.store(
                k_out + offs_pass[None, :],
                nkxp.to(K_ptr.dtype.element_ty),
                mask=m_td,
            )

        v_in = IN_ptr + in_base + Q_DIM + KV_DIM + kv_h * HEAD_DIM
        v_out = V_ptr + kv_out_base + kv_h * HEAD_DIM
        tl.store(
            v_out + offs_d[None, :],
            tl.load(v_in + offs_d[None, :], mask=m_td, other=0.0),
            mask=m_td,
        )


def split_qkv_rmsnorm_rope(
    input,
    sin,
    cos,
    q_hidden_size,
    kv_hidden_size,
    head_dim,
    eps=None,
    q_weight=None,
    k_weight=None,
    q_bias=None,
    k_bias=None,
    is_neox_style=True,
):
    validate_split_qkv(
        input,
        sin,
        cos,
        q_hidden_size,
        kv_hidden_size,
        head_dim,
        eps,
        q_weight,
        k_weight,
        q_bias,
        k_bias,
        is_neox_style,
    )
    assert input.device.type == "npu", "Triton requires NPU input"
    if input.shape[0] == 0:
        return tuple(
            input.new_empty((0, width))
            for width in (q_hidden_size, kv_hidden_size, kv_hidden_size)
        )
    _, num_vectorcore = get_device_properties()

    KV_BLOCK_SIZE = head_dim
    assert q_hidden_size % kv_hidden_size == 0
    Q_BLOCK_SIZE = q_hidden_size // kv_hidden_size * head_dim
    batch_size = input.shape[0]
    total_hidden_size = q_hidden_size + kv_hidden_size * 2
    q_output = torch.empty(
        batch_size, q_hidden_size, device=input.device, dtype=input.dtype
    )
    k_output = torch.empty(
        batch_size, kv_hidden_size, device=input.device, dtype=input.dtype
    )
    v_output = torch.empty(
        batch_size, kv_hidden_size, device=input.device, dtype=input.dtype
    )
    BIAS = q_bias is not None
    NORMS = eps is not None
    rope_dim = sin.shape[-1]
    half_rope = rope_dim // 2
    pass_dim = head_dim - rope_dim
    if (
        is_neox_style
        and input.is_contiguous()
        and sin.is_contiguous()
        and cos.is_contiguous()
        and head_dim <= 256
        and (head_dim & (head_dim - 1)) == 0
        and (half_rope & (half_rope - 1)) == 0
        and half_rope >= 16
        and (pass_dim == 0 or pass_dim % 32 == 0)
    ):
        nq = q_hidden_size // head_dim
        nkv = kv_hidden_size // head_dim
        t_blk = _choose_t_blk(batch_size, nkv, num_vectorcore)
        n_tasks = triton.cdiv(batch_size, t_blk) * nkv
        _split_qkv_rmsnorm_rope_fast_kernel[(min(num_vectorcore, n_tasks),)](
            input,
            sin,
            cos,
            q_output,
            k_output,
            v_output,
            q_weight,
            q_bias,
            k_weight,
            k_bias,
            batch_size,
            NQ=nq,
            NKV=nkv,
            HEAD_DIM=head_dim,
            ROPE_DIM=rope_dim,
            HALF_ROPE=half_rope,
            PASS_DIM_BLK=max(1, pass_dim),
            HAS_PASS=(pass_dim > 0),
            NORMS=NORMS,
            BIAS=BIAS,
            EPS=eps if NORMS else 0.0,
            T_BLK=t_blk,
        )
        return q_output, k_output, v_output

    n_cols = kv_hidden_size // KV_BLOCK_SIZE
    n_rows = (num_vectorcore + n_cols - 1) // n_cols
    split_qkv_rmsnorm_rope_kernel[(n_rows, n_cols, 1)](
        input,
        sin,
        cos,
        q_output,
        k_output,
        v_output,
        q_weight,
        q_bias,
        k_weight,
        k_bias,
        batch_size,
        q_hidden_size,
        kv_hidden_size,
        total_hidden_size,
        eps,
        Q_BLOCK_SIZE,
        KV_BLOCK_SIZE,
        BIAS,
        NORMS,
        head_dim,
        rope_dim,
        half_rope,
        pass_dim,
        DO_PARTIAL=(head_dim != rope_dim),
        DO_HALF=is_neox_style,
    )

    return q_output, k_output, v_output


@triton.jit
def split_qkvgate_gemma_rmsnorm_rope_kernel(
    input_ptr,
    sin_ptr,
    cos_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    gate_ptr,
    q_weight_ptr,
    k_weight_ptr,
    batch_size,
    q_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    eps: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    Q_GATE_BLOCK_SIZE: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    PASS_DIM: tl.constexpr,
):
    row_pid = tl.program_id(0)
    col_pid = tl.program_id(1)
    row_step = tl.num_programs(0)
    # q
    weight_values = tl.load(q_weight_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32) + 1.0
    input_offset = row_pid * total_hidden_size
    output_offset = row_pid * q_hidden_size
    input_offset_step = row_step * total_hidden_size
    output_offset_step = row_step * q_hidden_size
    qgate_hidden_size = q_hidden_size * 2

    for row_idx in tl.range(row_pid, batch_size, row_step):
        col_indices = col_pid * Q_GATE_BLOCK_SIZE + tl.arange(0, Q_GATE_BLOCK_SIZE)
        valid_mask = col_indices < qgate_hidden_size
        input_values = (
            tl.load(input_ptr + input_offset + col_indices, mask=valid_mask, other=0.0)
            .to(tl.float32)
            .reshape(Q_BLOCK_SIZE // HEAD_DIM, HEAD_DIM * 2)
        )
        q = al.extract_slice(
            input_values,
            offsets=(0, 0),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, HEAD_DIM),
            strides=(1, 1),
        ).reshape(Q_BLOCK_SIZE // HEAD_DIM, HEAD_DIM)

        gate = al.extract_slice(
            input_values,
            offsets=(0, HEAD_DIM),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, HEAD_DIM),
            strides=(1, 1),
        ).reshape(Q_BLOCK_SIZE // HEAD_DIM, HEAD_DIM)

        squares = q * q
        variances = tl.sum(squares, axis=1) / HEAD_DIM
        reciprocal_std = tl.rsqrt(variances + eps).reshape(Q_BLOCK_SIZE // HEAD_DIM, 1)
        normalized_values = q * reciprocal_std  # (Q_BLOCK_SIZE//HEAD_DIM, HEAD_DIM)
        normalized_values = normalized_values * weight_values

        # rope
        sc_offsets = row_idx * ROPE_DIM + tl.arange(0, ROPE_DIM)
        sin = (tl.load(sin_ptr + sc_offsets)).to(tl.float32).reshape(1, ROPE_DIM)
        cos = (tl.load(cos_ptr + sc_offsets)).to(tl.float32).reshape(1, ROPE_DIM)
        rot_x = al.extract_slice(
            normalized_values,
            offsets=(0, 0),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, ROPE_DIM),
            strides=(1, 1),
        )
        pass_x = al.extract_slice(
            normalized_values,
            offsets=(0, ROPE_DIM),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, PASS_DIM),
            strides=(1, 1),
        )
        x1 = al.extract_slice(
            rot_x,
            offsets=(0, 0),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        x2 = al.extract_slice(
            rot_x,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = tl.zeros((Q_BLOCK_SIZE // HEAD_DIM, ROPE_DIM), dtype=tl.float32)
        cat_x = al.insert_slice(
            cat_x,
            -x2,
            offsets=(0, 0),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = al.insert_slice(
            cat_x,
            x1,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        roped_q = cat_x * sin + rot_x * cos
        normalized_values = al.insert_slice(
            normalized_values,
            roped_q,
            offsets=(0, 0),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, ROPE_DIM),
            strides=(1, 1),
        )
        normalized_values = al.insert_slice(
            normalized_values,
            pass_x,
            offsets=(0, ROPE_DIM),
            sizes=(Q_BLOCK_SIZE // HEAD_DIM, PASS_DIM),
            strides=(1, 1),
        )

        # store
        col_indices_out = col_pid * Q_BLOCK_SIZE + tl.arange(0, Q_BLOCK_SIZE)
        valid_mask_out = col_indices_out < q_hidden_size
        tl.store(
            q_ptr + output_offset + col_indices_out,
            normalized_values.reshape(Q_BLOCK_SIZE).to(q_ptr.dtype.element_ty),
            mask=valid_mask_out,
        )
        tl.store(
            gate_ptr + output_offset + col_indices_out,
            gate.reshape(Q_BLOCK_SIZE).to(gate_ptr.dtype.element_ty),
            mask=valid_mask_out,
        )
        input_offset += input_offset_step
        output_offset += output_offset_step

    # k
    weight_values = tl.load(k_weight_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32) + 1.0
    input_offset = row_pid * total_hidden_size + q_hidden_size * 2
    output_offset = row_pid * kv_hidden_size
    output_offset_step = row_step * kv_hidden_size
    for row_idx in tl.range(row_pid, batch_size, row_step):
        col_indices = col_pid * KV_BLOCK_SIZE + tl.arange(0, KV_BLOCK_SIZE)
        valid_mask = col_indices < kv_hidden_size
        input_values = (
            tl.load(input_ptr + input_offset + col_indices, mask=valid_mask, other=0.0)
            .to(tl.float32)
            .reshape(KV_BLOCK_SIZE // HEAD_DIM, HEAD_DIM)
        )
        squares = input_values * input_values
        variances = tl.sum(squares, axis=1) / HEAD_DIM
        reciprocal_std = tl.rsqrt(variances + eps).reshape(KV_BLOCK_SIZE // HEAD_DIM, 1)
        normalized_values = (
            input_values * reciprocal_std
        )  # (KV_BLOCK_SIZE/HEAD_DIM, HEAD_DIM)
        normalized_values = normalized_values * weight_values

        # # rope
        sc_offsets = row_idx * ROPE_DIM + tl.arange(0, ROPE_DIM)
        sin = (tl.load(sin_ptr + sc_offsets)).to(tl.float32).reshape(1, ROPE_DIM)
        cos = (tl.load(cos_ptr + sc_offsets)).to(tl.float32).reshape(1, ROPE_DIM)

        rot_x = al.extract_slice(
            normalized_values,
            offsets=(0, 0),
            sizes=(KV_BLOCK_SIZE // HEAD_DIM, ROPE_DIM),
            strides=(1, 1),
        )
        pass_x = al.extract_slice(
            normalized_values,
            offsets=(0, ROPE_DIM),
            sizes=(KV_BLOCK_SIZE // HEAD_DIM, PASS_DIM),
            strides=(1, 1),
        )
        x1 = al.extract_slice(
            rot_x,
            offsets=(0, 0),
            sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        x2 = al.extract_slice(
            rot_x,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = tl.zeros((KV_BLOCK_SIZE // HEAD_DIM, ROPE_DIM), dtype=tl.float32)
        cat_x = al.insert_slice(
            cat_x,
            -x2,
            offsets=(0, 0),
            sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = al.insert_slice(
            cat_x,
            x1,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(KV_BLOCK_SIZE // HEAD_DIM, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        roped_k = cat_x * sin + rot_x * cos
        normalized_values = al.insert_slice(
            normalized_values,
            roped_k,
            offsets=(0, 0),
            sizes=(KV_BLOCK_SIZE // HEAD_DIM, ROPE_DIM),
            strides=(1, 1),
        )
        normalized_values = al.insert_slice(
            normalized_values,
            pass_x,
            offsets=(0, ROPE_DIM),
            sizes=(KV_BLOCK_SIZE // HEAD_DIM, PASS_DIM),
            strides=(1, 1),
        )

        # store
        tl.store(
            k_ptr + output_offset + col_indices,
            normalized_values.reshape(KV_BLOCK_SIZE).to(k_ptr.dtype.element_ty),
            mask=valid_mask,
        )
        input_offset += input_offset_step
        output_offset += output_offset_step

    # v
    input_offset = row_pid * total_hidden_size + q_hidden_size * 2 + kv_hidden_size
    output_offset = row_pid * kv_hidden_size
    for _ in tl.range(row_pid, batch_size, row_step):
        col_indices = col_pid * KV_BLOCK_SIZE + tl.arange(0, KV_BLOCK_SIZE)
        valid_mask = col_indices < kv_hidden_size
        input_values = tl.load(
            input_ptr + input_offset + col_indices, mask=valid_mask, other=0.0
        )
        tl.store(v_ptr + output_offset + col_indices, input_values, mask=valid_mask)
        input_offset += input_offset_step
        output_offset += output_offset_step


kernels = {}


@triton.jit(do_not_specialize=["T"])
def _split_qkvgate_gemma_rmsnorm_rope_fast_kernel(
    IN_ptr,
    SIN_ptr,
    COS_ptr,
    Q_ptr,
    K_ptr,
    V_ptr,
    GATE_ptr,
    QW_ptr,
    KW_ptr,
    T,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    PASS_DIM_BLK: tl.constexpr,
    HAS_PASS: tl.constexpr,
    EPS: tl.constexpr,
    T_BLK: tl.constexpr,
):
    """Single-pass 2D-vectorized split Q/gate/K/V + GemmaRMSNorm + RoPE without slice ops."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    GQA: tl.constexpr = NQ // NKV
    Q_DIM: tl.constexpr = NQ * HEAD_DIM
    KV_DIM: tl.constexpr = NKV * HEAD_DIM
    TOTAL_DIM: tl.constexpr = 2 * Q_DIM + 2 * KV_DIM

    offs_t = tl.arange(0, T_BLK)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_hr = tl.arange(0, HALF_ROPE)
    if HAS_PASS:
        offs_pass = ROPE_DIM + tl.arange(0, PASS_DIM_BLK)

    qw_r0 = (tl.load(QW_ptr + offs_hr).to(tl.float32) + 1.0)[None, :]
    qw_r1 = (tl.load(QW_ptr + HALF_ROPE + offs_hr).to(tl.float32) + 1.0)[None, :]
    kw_r0 = (tl.load(KW_ptr + offs_hr).to(tl.float32) + 1.0)[None, :]
    kw_r1 = (tl.load(KW_ptr + HALF_ROPE + offs_hr).to(tl.float32) + 1.0)[None, :]
    if HAS_PASS:
        qw_p = (tl.load(QW_ptr + offs_pass).to(tl.float32) + 1.0)[None, :]
        kw_p = (tl.load(KW_ptr + offs_pass).to(tl.float32) + 1.0)[None, :]

    n_tb = (T + T_BLK - 1) // T_BLK
    total_tasks = n_tb * NKV
    for task in range(pid, total_tasks, n_progs):
        tb = task // NKV
        kv_h = task - tb * NKV
        rows = tb * T_BLK + offs_t
        m_t = rows < T
        m_td = m_t[:, None]

        sin0 = tl.load(
            SIN_ptr + rows[:, None] * ROPE_DIM + offs_hr[None, :],
            mask=m_td,
            other=0.0,
        ).to(tl.float32)
        sin1 = tl.load(
            SIN_ptr + rows[:, None] * ROPE_DIM + HALF_ROPE + offs_hr[None, :],
            mask=m_td,
            other=0.0,
        ).to(tl.float32)
        cos0 = tl.load(
            COS_ptr + rows[:, None] * ROPE_DIM + offs_hr[None, :],
            mask=m_td,
            other=0.0,
        ).to(tl.float32)
        cos1 = tl.load(
            COS_ptr + rows[:, None] * ROPE_DIM + HALF_ROPE + offs_hr[None, :],
            mask=m_td,
            other=0.0,
        ).to(tl.float32)

        in_base = rows[:, None] * TOTAL_DIM
        q_out_base = rows[:, None] * Q_DIM
        kv_out_base = rows[:, None] * KV_DIM

        for g in range(GQA):
            h = kv_h * GQA + g
            q_in = IN_ptr + in_base + (2 * h) * HEAD_DIM
            g_in = IN_ptr + in_base + (2 * h + 1) * HEAD_DIM
            q_out = Q_ptr + q_out_base + h * HEAD_DIM
            g_out = GATE_ptr + q_out_base + h * HEAD_DIM

            tl.store(
                g_out + offs_d[None, :],
                tl.load(g_in + offs_d[None, :], mask=m_td, other=0.0),
                mask=m_td,
            )

            x1 = tl.load(q_in + offs_hr[None, :], mask=m_td, other=0.0).to(tl.float32)
            x2 = tl.load(q_in + HALF_ROPE + offs_hr[None, :], mask=m_td, other=0.0).to(
                tl.float32
            )
            sq = tl.sum(x1 * x1, axis=1, keep_dims=True) + tl.sum(
                x2 * x2, axis=1, keep_dims=True
            )
            if HAS_PASS:
                xp = tl.load(q_in + offs_pass[None, :], mask=m_td, other=0.0).to(
                    tl.float32
                )
                sq = sq + tl.sum(xp * xp, axis=1, keep_dims=True)
            rstd = tl.rsqrt(sq * (1.0 / HEAD_DIM) + EPS)
            nx1 = x1 * rstd * qw_r0
            nx2 = x2 * rstd * qw_r1
            tl.store(
                q_out + offs_hr[None, :],
                (nx1 * cos0 - nx2 * sin0).to(Q_ptr.dtype.element_ty),
                mask=m_td,
            )
            tl.store(
                q_out + HALF_ROPE + offs_hr[None, :],
                (nx2 * cos1 + nx1 * sin1).to(Q_ptr.dtype.element_ty),
                mask=m_td,
            )
            if HAS_PASS:
                tl.store(
                    q_out + offs_pass[None, :],
                    (xp * rstd * qw_p).to(Q_ptr.dtype.element_ty),
                    mask=m_td,
                )

        k_in = IN_ptr + in_base + 2 * Q_DIM + kv_h * HEAD_DIM
        k_out = K_ptr + kv_out_base + kv_h * HEAD_DIM
        kx1 = tl.load(k_in + offs_hr[None, :], mask=m_td, other=0.0).to(tl.float32)
        kx2 = tl.load(k_in + HALF_ROPE + offs_hr[None, :], mask=m_td, other=0.0).to(
            tl.float32
        )
        ksq = tl.sum(kx1 * kx1, axis=1, keep_dims=True) + tl.sum(
            kx2 * kx2, axis=1, keep_dims=True
        )
        if HAS_PASS:
            kxp = tl.load(k_in + offs_pass[None, :], mask=m_td, other=0.0).to(
                tl.float32
            )
            ksq = ksq + tl.sum(kxp * kxp, axis=1, keep_dims=True)
        krstd = tl.rsqrt(ksq * (1.0 / HEAD_DIM) + EPS)
        nkx1 = kx1 * krstd * kw_r0
        nkx2 = kx2 * krstd * kw_r1
        tl.store(
            k_out + offs_hr[None, :],
            (nkx1 * cos0 - nkx2 * sin0).to(K_ptr.dtype.element_ty),
            mask=m_td,
        )
        tl.store(
            k_out + HALF_ROPE + offs_hr[None, :],
            (nkx2 * cos1 + nkx1 * sin1).to(K_ptr.dtype.element_ty),
            mask=m_td,
        )
        if HAS_PASS:
            tl.store(
                k_out + offs_pass[None, :],
                (kxp * krstd * kw_p).to(K_ptr.dtype.element_ty),
                mask=m_td,
            )

        v_in = IN_ptr + in_base + 2 * Q_DIM + KV_DIM + kv_h * HEAD_DIM
        v_out = V_ptr + kv_out_base + kv_h * HEAD_DIM
        tl.store(
            v_out + offs_d[None, :],
            tl.load(v_in + offs_d[None, :], mask=m_td, other=0.0),
            mask=m_td,
        )


def split_qkvgate_gemma_rmsnorm_rope(
    input,
    sin,
    cos,
    q_hidden_size,
    kv_hidden_size,
    head_dim,
    rope_dim,
    eps,
    q_weight,
    k_weight,
):
    validate_split_qkvgate(
        input,
        sin,
        cos,
        q_hidden_size,
        kv_hidden_size,
        head_dim,
        rope_dim,
        eps,
        q_weight,
        k_weight,
    )
    assert input.device.type == "npu", "Triton requires NPU input"
    if input.shape[0] == 0:
        return tuple(
            input.new_empty((0, width))
            for width in (q_hidden_size, kv_hidden_size, kv_hidden_size, q_hidden_size)
        )
    _, num_vectorcore = get_device_properties()

    KV_BLOCK_SIZE = triton.next_power_of_2(head_dim)
    assert KV_BLOCK_SIZE == head_dim
    assert q_hidden_size % kv_hidden_size == 0
    Q_BLOCK_SIZE = q_hidden_size // kv_hidden_size * head_dim
    Q_GATE_BLOCK_SIZE = Q_BLOCK_SIZE * 2
    batch_size = input.shape[0]
    total_hidden_size = q_hidden_size * 2 + kv_hidden_size * 2
    q_output = torch.empty(
        batch_size, q_hidden_size, device=input.device, dtype=input.dtype
    )
    k_output = torch.empty(
        batch_size, kv_hidden_size, device=input.device, dtype=input.dtype
    )
    v_output = torch.empty(
        batch_size, kv_hidden_size, device=input.device, dtype=input.dtype
    )
    gate_output = torch.empty(
        batch_size, q_hidden_size, device=input.device, dtype=input.dtype
    )
    half_rope = rope_dim // 2
    pass_dim = head_dim - rope_dim
    if (
        input.is_contiguous()
        and sin.is_contiguous()
        and cos.is_contiguous()
        and head_dim <= 256
        and (half_rope & (half_rope - 1)) == 0
        and half_rope >= 16
        and (pass_dim == 0 or pass_dim % 32 == 0)
    ):
        nq = q_hidden_size // head_dim
        nkv = kv_hidden_size // head_dim
        t_blk = _choose_t_blk(batch_size, nkv, num_vectorcore)
        n_tasks = triton.cdiv(batch_size, t_blk) * nkv
        _split_qkvgate_gemma_rmsnorm_rope_fast_kernel[(min(num_vectorcore, n_tasks),)](
            input,
            sin,
            cos,
            q_output,
            k_output,
            v_output,
            gate_output,
            q_weight,
            k_weight,
            batch_size,
            NQ=nq,
            NKV=nkv,
            HEAD_DIM=head_dim,
            ROPE_DIM=rope_dim,
            HALF_ROPE=half_rope,
            PASS_DIM_BLK=max(1, pass_dim),
            HAS_PASS=(pass_dim > 0),
            EPS=eps,
            T_BLK=t_blk,
        )
        return q_output, k_output, v_output, gate_output

    n_cols = kv_hidden_size // KV_BLOCK_SIZE
    n_rows = (num_vectorcore + n_cols - 1) // n_cols
    split_qkvgate_gemma_rmsnorm_rope_kernel[(n_rows, n_cols, 1)](
        input,
        sin,
        cos,
        q_output,
        k_output,
        v_output,
        gate_output,
        q_weight,
        k_weight,
        batch_size,
        q_hidden_size,
        kv_hidden_size,
        total_hidden_size,
        eps,
        Q_BLOCK_SIZE,
        Q_GATE_BLOCK_SIZE,
        KV_BLOCK_SIZE,
        head_dim,
        rope_dim,
        half_rope,
        pass_dim,
    )

    return q_output, k_output, v_output, gate_output
