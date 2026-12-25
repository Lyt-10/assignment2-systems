"""CS336 §4.2.2–3：FlashAttention-2。B/C 共用编译反向，C/D 共用 Triton 前向。"""

import math
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


Q_TILE_SIZE = 32
K_TILE_SIZE = 16


def _dot_fp32(a, b):
    """低精度 CUDA 矩阵乘法直接输出 FP32，避免点积先舍入再参与指数运算。"""
    if a.is_cuda and a.dtype in (torch.float16, torch.bfloat16):
        x = a.reshape(-1, *a.shape[-2:])
        y = b.reshape(-1, *b.shape[-2:])
        return torch.bmm(x, y, out_dtype=torch.float32).reshape(*a.shape[:-1], b.size(-1))
    if a.dtype in (torch.float16, torch.bfloat16):
        return a.float() @ b.float()
    return a @ b


def flash_backward_pytorch(q, k, v, out, grad_out, lse, is_causal):
    """讲义式 (13)–(19)。从 LSE 重算概率，反向中仍可能分配 Nq × Nk 的矩阵。"""
    scale = 1 / math.sqrt(q.size(-1))
    # D_i = <O_i, dO_i> = sum_j P_ij * dP_ij，每个 Query 只需一个标量。
    delta = (out.to(lse.dtype) * grad_out.to(lse.dtype)).sum(dim=-1, keepdim=True)
    scores = _dot_fp32(q, k.transpose(-2, -1)) * scale
    if is_causal:
        rows = torch.arange(q.size(-2), device=q.device)
        cols = torch.arange(k.size(-2), device=q.device)
        scores = scores.masked_fill(cols[None, :] > rows[:, None], -torch.inf)
    p = torch.exp(scores - lse.unsqueeze(-1))
    dv = p.to(grad_out.dtype).transpose(-2, -1) @ grad_out
    dp = _dot_fp32(grad_out, v.transpose(-2, -1))
    ds = (p * (dp - delta)).to(q.dtype)
    dq = _dot_fp32(ds, k) * scale
    dk = _dot_fp32(ds.transpose(-2, -1), q) * scale
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


# CPU 只负责正确性检查，aot_eager 无需 Windows 的 cl.exe。GPU 使用 Inductor。
_gpu_backward = torch.compile(flash_backward_pytorch, fullgraph=True)
_cpu_backward = torch.compile(flash_backward_pytorch, fullgraph=True, backend="aot_eager")


@once_differentiable
def _compiled_backward(ctx, grad_out):
    lse, q, k, v, out = ctx.saved_tensors
    fn = _gpu_backward if q.is_cuda else _cpu_backward
    grads = fn(q, k, v, out, grad_out, lse, ctx.is_causal)
    return *grads, None  # 第四个输入 is_causal 是布尔值，没有梯度。


class FlashAttentionPyTorch(torch.autograd.Function):
    """输入 Q [..., Nq, D]，K 和 V [..., Nk, D]。每个前导维度独立计算。"""

    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        if q.ndim < 2 or q.shape[:-2] != k.shape[:-2] or k.shape != v.shape or q.shape[-1] != k.shape[-1]:
            raise ValueError("Expected Q [..., Nq, D] and K, V [..., Nk, D] with matching leading dimensions")
        n_queries, d = q.shape[-2:]
        n_keys = k.shape[-2]
        if min(n_queries, n_keys, d) == 0:
            raise ValueError("Attention requires nonempty query, key and feature dimensions")

        scale = 1 / math.sqrt(d)
        # 半精度输入也用 FP32 维护统计量和加权和，最后写回时恢复输入精度。
        acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        out = torch.empty_like(q)
        lse = torch.empty(q.shape[:-1], device=q.device, dtype=acc_dtype)

        for i in range(0, n_queries, Q_TILE_SIZE):
            # 固定一组 Query。切片会自动截断最后一个不满块的区间。
            qi = q[..., i : i + Q_TILE_SIZE, :].to(acc_dtype)
            # 保留末尾的 1，让每个 Query 的统计量沿该行的所有列广播。
            m = qi.new_full((*qi.shape[:-1], 1), -torch.inf)
            ell = torch.zeros_like(m)
            acc = torch.zeros_like(qi)

            for j in range(0, n_keys, K_TILE_SIZE):
                kj = k[..., j : j + K_TILE_SIZE, :].to(acc_dtype)
                vj = v[..., j : j + K_TILE_SIZE, :].to(acc_dtype)
                scores = (qi @ kj.transpose(-2, -1)) * scale
                if is_causal:
                    # 比较全局 token 位置，不能在每个块里都从 0 重新计数。
                    rows = torch.arange(i, i + qi.shape[-2], device=q.device)
                    cols = torch.arange(j, j + kj.shape[-2], device=q.device)
                    scores.masked_fill_(cols[None, :] > rows[:, None], -torch.inf)

                # 换到同一个最大值基准。旧的分母和分子必须一起乘 alpha。
                m_new = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
                alpha = torch.exp(m - m_new)
                p_tilde = torch.exp(scores - m_new)
                ell = alpha * ell + p_tilde.sum(dim=-1, keepdim=True)
                acc = alpha * acc + p_tilde @ vj
                m = m_new

            # 所有 Key 处理完才归一化。每个 Query 有 D 个输出，但只有一个 LSE。
            out[..., i : i + Q_TILE_SIZE, :] = acc / ell
            lse[..., i : i + Q_TILE_SIZE] = (m + ell.log()).squeeze(-1)

        ctx.save_for_backward(lse, q, k, v, out)
        ctx.is_causal = is_causal
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        return _compiled_backward(ctx, *grad_outputs)


@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS, scale,
    D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
    is_causal: tl.constexpr,
):
    # Grid 的两个坐标分别选中 Query 块和样本。一个 program 独占这一块 O 和 L。
    first_q = tl.program_id(0) * BQ
    batch = tl.program_id(1)
    q_block = tl.make_block_ptr(
        base=Q_ptr + batch * stride_qb, shape=(N_QUERIES, D), strides=(stride_qq, stride_qd),
        offsets=(first_q, 0), block_shape=(BQ, D), order=(1, 0),
    )
    k_block = tl.make_block_ptr(
        base=K_ptr + batch * stride_kb, shape=(N_KEYS, D), strides=(stride_kk, stride_kd),
        offsets=(0, 0), block_shape=(BK, D), order=(1, 0),
    )
    v_block = tl.make_block_ptr(
        base=V_ptr + batch * stride_vb, shape=(N_KEYS, D), strides=(stride_vk, stride_vd),
        offsets=(0, 0), block_shape=(BK, D), order=(1, 0),
    )
    o_block = tl.make_block_ptr(
        base=O_ptr + batch * stride_ob, shape=(N_QUERIES, D), strides=(stride_oq, stride_od),
        offsets=(first_q, 0), block_shape=(BQ, D), order=(1, 0),
    )
    l_block = tl.make_block_ptr(
        base=L_ptr + batch * stride_lb, shape=(N_QUERIES,), strides=(stride_lq,),
        offsets=(first_q,), block_shape=(BQ,), order=(0,),
    )

    # Q 只读一次。m、ell 各有 BQ 个标量，acc 为每行保留 D 个分量。
    qi = tl.load(q_block, boundary_check=(0,), padding_option="zero")
    m = tl.full((BQ,), -float("inf"), tl.float32)
    ell = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)
    rows = first_q + tl.arange(0, BQ)
    end_k = N_KEYS
    if is_causal:
        # 比整个 Query 块都靠后的 Key 不必读取。
        end_k = tl.minimum(N_KEYS, first_q + BQ)

    for j in range(0, end_k, BK):
        kj = tl.load(k_block, boundary_check=(0,), padding_option="zero")
        vj = tl.load(v_block, boundary_check=(0,), padding_option="zero")
        # 对 FP32 输入禁用 TF32 截断，方便逐项对照 PyTorch。
        scores = tl.dot(qi, tl.trans(kj), input_precision="ieee") * scale
        cols = j + tl.arange(0, BK)
        # 补零的 Key 仍会产生 exp(0)，必须在归约前排除无效列。
        scores = tl.where(cols[None, :] < N_KEYS, scores, -float("inf"))
        if is_causal:
            scores += tl.where(cols[None, :] > rows[:, None], -1.0e6, 0.0)

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        alpha = tl.exp(m - m_new)
        p_tilde = tl.exp(scores - m_new[:, None])
        ell = alpha * ell + tl.sum(p_tilde, axis=1)
        acc = tl.dot(p_tilde.to(vj.dtype), vj, acc=alpha[:, None] * acc, input_precision="ieee")
        m = m_new
        k_block = tl.advance(k_block, (BK, 0))
        v_block = tl.advance(v_block, (BK, 0))

    tl.store(o_block, (acc / ell[:, None]).to(O_ptr.dtype.element_ty), boundary_check=(0,))
    tl.store(l_block, m + tl.log(ell), boundary_check=(0,))


class FlashAttentionTriton(torch.autograd.Function):
    """将独立的前导维度合并为 batch，用一个 Triton kernel 完成注意力前向。"""

    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        if not q.is_cuda or k.device != q.device or v.device != q.device:
            raise ValueError("Q, K and V must be on the same CUDA device")
        if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise TypeError("Expected matching float32, float16 or bfloat16 inputs")
        if q.ndim < 2 or q.shape[:-2] != k.shape[:-2] or k.shape != v.shape or q.shape[-1] != k.shape[-1]:
            raise ValueError("Expected Q [..., Nq, D] and K, V [..., Nk, D] with matching leading dimensions")
        n_queries, d = q.shape[-2:]
        n_keys = k.shape[-2]
        if d < 16 or d & (d - 1):
            raise ValueError("Triton attention requires a power-of-two head dimension of at least 16")
        if q.numel() == 0 or n_keys == 0:
            raise ValueError("Triton attention requires nonempty inputs")

        # [B, H, N, D] → [B*H, N, D]。三维输入的 batch 大小不变。
        q3 = q.reshape(-1, n_queries, d)
        k3 = k.reshape(-1, n_keys, d)
        v3 = v.reshape(-1, n_keys, d)
        out = q.new_empty(q3.shape)
        lse = torch.empty(q3.shape[:-1], device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(n_queries, Q_TILE_SIZE), q3.shape[0])
        with torch.cuda.device(q.device):
            flash_fwd_kernel[grid](
                q3, k3, v3, out, lse,
                q3.stride(0), q3.stride(1), q3.stride(2),
                k3.stride(0), k3.stride(1), k3.stride(2),
                v3.stride(0), v3.stride(1), v3.stride(2),
                out.stride(0), out.stride(1), out.stride(2),
                lse.stride(0), lse.stride(1),
                n_queries, n_keys, 1 / math.sqrt(d),
                tl.constexpr(d), tl.constexpr(Q_TILE_SIZE), tl.constexpr(K_TILE_SIZE), tl.constexpr(is_causal),
            )
        out = out.view(q.shape)
        lse = lse.view(q.shape[:-1])
        ctx.save_for_backward(lse, q, k, v, out)
        ctx.is_causal = is_causal
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        return _compiled_backward(ctx, *grad_outputs)


# §4.2.3，Algorithm 2。三个 kernel 之间仅共享每行一个数的 delta 和前向留下的 LSE。
@triton.jit
def _row_delta(O_ptr, DO, Delta, N_ROWS, D: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offsets = rows[:, None] * D + tl.arange(0, D)[None, :]
    o = tl.load(O_ptr + offsets, mask=rows[:, None] < N_ROWS, other=0.0).to(tl.float32)
    do = tl.load(DO + offsets, mask=rows[:, None] < N_ROWS, other=0.0).to(tl.float32)
    tl.store(Delta + rows, tl.sum(o * do, axis=1), mask=rows < N_ROWS)


def _recompute_p_ds(q, k, v, do, lse, delta, rows, cols, nq, nk, scale, CAUSAL: tl.constexpr):
    # 内联到后面两个 kernel。无效行和列在指数运算前都要屏蔽。
    valid = (rows[:, None] < nq) & (cols[None, :] < nk)
    if CAUSAL:
        valid = valid & (rows[:, None] >= cols[None, :])
    s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
    p = tl.exp(tl.where(valid, s - lse[:, None], -float("inf")))
    dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    ds = p * (dp - delta[:, None])
    return p, ds


# 这个函数只在内核中调用。让类型检查器看到它返回的二元组，运行时仍由 Triton 内联。
if not TYPE_CHECKING:
    _recompute_p_ds = triton.jit(_recompute_p_ds)


@triton.jit
def _backward_dkv(
    Q, K, V, DO, LSE, Delta, DK, DV, nq, nk, scale,
    D: tl.constexpr, BLOCK: tl.constexpr, CAUSAL: tl.constexpr,
):
    # 固定一个 K/V 块，遍历所有可能关注它的 Query。每块梯度只有一个写入者。
    start_k = tl.program_id(0) * BLOCK
    b = tl.program_id(1)
    cols = start_k + tl.arange(0, BLOCK)
    features = tl.arange(0, D)
    k_offsets = (b * nk + cols[:, None]) * D + features[None, :]
    k = tl.load(K + k_offsets, mask=cols[:, None] < nk, other=0.0)
    v = tl.load(V + k_offsets, mask=cols[:, None] < nk, other=0.0)
    dk = tl.zeros((BLOCK, D), tl.float32)
    dv = tl.zeros((BLOCK, D), tl.float32)
    start_q = 0
    if CAUSAL:
        start_q = start_k
    for i in range(start_q, nq, BLOCK):
        rows = i + tl.arange(0, BLOCK)
        q_rows = b * nq + rows
        q_offsets = q_rows[:, None] * D + features[None, :]
        q = tl.load(Q + q_offsets, mask=rows[:, None] < nq, other=0.0)
        do = tl.load(DO + q_offsets, mask=rows[:, None] < nq, other=0.0)
        lse = tl.load(LSE + q_rows, mask=rows < nq, other=0.0)
        delta = tl.load(Delta + q_rows, mask=rows < nq, other=0.0)
        p, ds = _recompute_p_ds(q, k, v, do, lse, delta, rows, cols, nq, nk, scale, CAUSAL)
        dv = tl.dot(tl.trans(p.to(do.dtype)), do, acc=dv, input_precision="ieee")
        dk = tl.dot(tl.trans(ds.to(q.dtype)), q, acc=dk, input_precision="ieee")
    tl.store(DK + k_offsets, dk * scale, mask=cols[:, None] < nk)
    tl.store(DV + k_offsets, dv, mask=cols[:, None] < nk)


@triton.jit
def _backward_dq(
    Q, K, V, DO, LSE, Delta, DQ, nq, nk, scale,
    D: tl.constexpr, BLOCK: tl.constexpr, CAUSAL: tl.constexpr,
):
    # 固定 Query，第二次重算局部 P、dS，换取 dQ 无需跨 program 原子累加。
    start_q = tl.program_id(0) * BLOCK
    b = tl.program_id(1)
    rows = start_q + tl.arange(0, BLOCK)
    features = tl.arange(0, D)
    q_rows = b * nq + rows
    q_offsets = q_rows[:, None] * D + features[None, :]
    q = tl.load(Q + q_offsets, mask=rows[:, None] < nq, other=0.0)
    do = tl.load(DO + q_offsets, mask=rows[:, None] < nq, other=0.0)
    lse = tl.load(LSE + q_rows, mask=rows < nq, other=0.0)
    delta = tl.load(Delta + q_rows, mask=rows < nq, other=0.0)
    dq = tl.zeros((BLOCK, D), tl.float32)
    end_k = nk
    if CAUSAL:
        end_k = tl.minimum(nk, start_q + BLOCK)
    for j in range(0, end_k, BLOCK):
        cols = j + tl.arange(0, BLOCK)
        k_offsets = (b * nk + cols[:, None]) * D + features[None, :]
        k = tl.load(K + k_offsets, mask=cols[:, None] < nk, other=0.0)
        v = tl.load(V + k_offsets, mask=cols[:, None] < nk, other=0.0)
        _, ds = _recompute_p_ds(q, k, v, do, lse, delta, rows, cols, nq, nk, scale, CAUSAL)
        dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision="ieee")
    tl.store(DQ + q_offsets, dq * scale, mask=rows[:, None] < nq)


class FlashAttentionFullTriton(FlashAttentionTriton):
    """版本 D 直接继承 C 的前向，只替换反向，便于公平比较。"""

    @staticmethod
    def backward(ctx, *grad_outputs):
        return FlashAttentionFullTriton._backward(ctx, *grad_outputs)

    @staticmethod
    @once_differentiable
    def _backward(ctx, grad_out):
        lse, q, k, v, out = ctx.saved_tensors
        # 反向用连续地址访问；本来就连续的输入不会额外复制。
        q, k, v, do = (x.contiguous() for x in (q, k, v, grad_out))
        nq, d = q.shape[-2:]
        nk = k.size(-2)
        batch = q.numel() // (nq * d)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        delta = torch.empty_like(lse)
        # 宽头的 K、V、dK、dV 同时驻留，缩小块以适配 3050 Ti 的共享内存上限。
        block = 16 if d >= 128 else 32
        scale = 1 / math.sqrt(d)
        with torch.cuda.device(q.device):
            _row_delta[(triton.cdiv(batch * nq, block),)](
                out, do, delta, batch * nq, tl.constexpr(d), tl.constexpr(block),
            )
            # .run(..., grid=..., warmup=False) 等价于 kernel[grid](...)，num_stages 是启动选项。
            _backward_dkv.run(
                q, k, v, do, lse, delta, dk, dv, nq, nk, scale,
                tl.constexpr(d), tl.constexpr(block), tl.constexpr(ctx.is_causal),
                grid=(triton.cdiv(nk, block), batch), warmup=False, num_stages=2,
            )
            _backward_dq.run(
                q, k, v, do, lse, delta, dq, nq, nk, scale,
                tl.constexpr(d), tl.constexpr(block), tl.constexpr(ctx.is_causal),
                grid=(triton.cdiv(nq, block), batch), warmup=False, num_stages=2,
            )
        return dq, dk, dv, None
