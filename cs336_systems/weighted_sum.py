"""CS336 §4.2.1：手写 Triton 加权求和。运行 uv run python -m cs336_systems.weighted_sum。"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# 一个 program 负责 16 行，每轮处理 64 列。逻辑块的元素数不等于线程数。
ROWS_TILE = 16
COLS_TILE = 64


def weighted_sum_pytorch(x, weight):
    """参考实现：[..., D] 和 [D] 逐元素相乘，沿最后一维求和。"""
    return (x * weight).sum(dim=-1)


@triton.jit
def weighted_sum_fwd(
    x_ptr, w_ptr, y_ptr, stride_row, stride_col, stride_w,
    rows, d, R: tl.constexpr, C: tl.constexpr,
):
    first_row = tl.program_id(0) * R
    # 指针只描述要访问的区域。真正读取发生在 tl.load。
    x_block = tl.make_block_ptr(
        base=x_ptr, shape=(rows, d), strides=(stride_row, stride_col),
        offsets=(first_row, 0), block_shape=(R, C), order=(1, 0),
    )
    w_block = tl.make_block_ptr(
        base=w_ptr, shape=(d,), strides=(stride_w,),
        offsets=(0,), block_shape=(C,), order=(0,),
    )
    y_block = tl.make_block_ptr(
        base=y_ptr, shape=(rows,), strides=(1,),
        offsets=(first_row,), block_shape=(R,), order=(0,),
    )

    acc = tl.zeros((R,), dtype=tl.float32)
    for _ in range(tl.cdiv(d, C)):
        x = tl.load(x_block, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        w = tl.load(w_block, boundary_check=(0,), padding_option="zero").to(tl.float32)
        acc += tl.sum(x * w[None, :], axis=1)
        x_block = tl.advance(x_block, (0, C))
        w_block = tl.advance(w_block, (C,))
    tl.store(y_block, acc.to(y_ptr.dtype.element_ty), boundary_check=(0,))


@triton.jit
def weighted_sum_bwd(
    x_ptr, w_ptr, dy_ptr, dx_ptr, partial_ptr,
    stride_row, stride_col, stride_w, stride_dy,
    rows, d, R: tl.constexpr, C: tl.constexpr,
):
    pid = tl.program_id(0)
    first_row = pid * R
    x_block = tl.make_block_ptr(
        base=x_ptr, shape=(rows, d), strides=(stride_row, stride_col),
        offsets=(first_row, 0), block_shape=(R, C), order=(1, 0),
    )
    w_block = tl.make_block_ptr(
        base=w_ptr, shape=(d,), strides=(stride_w,),
        offsets=(0,), block_shape=(C,), order=(0,),
    )
    dy_block = tl.make_block_ptr(
        base=dy_ptr, shape=(rows,), strides=(stride_dy,),
        offsets=(first_row,), block_shape=(R,), order=(0,),
    )
    # dx 和 partial 都由 Python 端按连续布局新建。
    dx_block = tl.make_block_ptr(
        base=dx_ptr, shape=(rows, d), strides=(d, 1),
        offsets=(first_row, 0), block_shape=(R, C), order=(1, 0),
    )
    partial_block = tl.make_block_ptr(
        base=partial_ptr, shape=(tl.num_programs(0), d), strides=(d, 1),
        offsets=(pid, 0), block_shape=(1, C), order=(1, 0),
    )

    # 同一行的所有列共享同一个上游梯度，只需加载一次。
    dy = tl.load(dy_block, boundary_check=(0,), padding_option="zero").to(tl.float32)
    for _ in range(tl.cdiv(d, C)):
        x = tl.load(x_block, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        w = tl.load(w_block, boundary_check=(0,), padding_option="zero").to(tl.float32)
        dx = dy[:, None] * w[None, :]
        tl.store(dx_block, dx.to(dx_ptr.dtype.element_ty), boundary_check=(0, 1))

        # 一个 program 只写 partial[pid]，不会与其他 program 争写同一份 dw。
        partial = tl.sum(x * dy[:, None], axis=0, keep_dims=True)
        tl.store(partial_block, partial, boundary_check=(1,))
        x_block = tl.advance(x_block, (0, C))
        w_block = tl.advance(w_block, (C,))
        dx_block = tl.advance(dx_block, (0, C))
        partial_block = tl.advance(partial_block, (0, C))


class WeightedSumFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        rows, d = x.shape
        y = x.new_empty(rows)
        grid = (triton.cdiv(rows, ROWS_TILE),)
        with torch.cuda.device(x.device):
            weighted_sum_fwd[grid](
                x, weight, y, x.stride(0), x.stride(1), weight.stride(0),
                rows, d, tl.constexpr(ROWS_TILE), tl.constexpr(COLS_TILE),
            )
        ctx.save_for_backward(x, weight)
        return y

    @staticmethod
    def backward(ctx, *grad_outputs):
        return WeightedSumFunc._backward(ctx, *grad_outputs)

    @staticmethod
    @once_differentiable
    def _backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        rows, d = x.shape
        groups = (rows + ROWS_TILE - 1) // ROWS_TILE
        dx = x.new_empty((rows, d))
        partial = torch.empty((groups, d), device=x.device, dtype=torch.float32)
        with torch.cuda.device(x.device):
            weighted_sum_bwd[(groups,)](
                x, weight, grad_out, dx, partial,
                x.stride(0), x.stride(1), weight.stride(0), grad_out.stride(0),
                rows, d, tl.constexpr(ROWS_TILE), tl.constexpr(COLS_TILE),
            )
        dw = partial.sum(dim=0).to(weight.dtype)
        return dx, dw


def weighted_sum(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """对最后一维加权求和，支持 CUDA 上同精度的 FP32、FP16、BF16 输入和一阶梯度。"""
    if x.ndim < 1 or weight.shape != (x.shape[-1],):
        raise ValueError("Expected x[..., D] and weight[D]")
    if not x.is_cuda or weight.device != x.device:
        raise ValueError("x and weight must be on the same CUDA device")
    if x.dtype != weight.dtype or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("Expected matching float32, float16 or bfloat16 inputs")
    if x.numel() == 0:
        return weighted_sum_pytorch(x, weight)
    # 在自定义 Function 外变形，PyTorch 会把 dx 自动还原到 x 的原始形状。
    matrix = x.reshape(-1, x.shape[-1])
    y = WeightedSumFunc.apply(matrix, weight)
    return y.reshape(x.shape[:-1])


def main():
    if not torch.cuda.is_available():
        raise SystemExit("This Triton example requires a CUDA GPU.")
    print(f"{torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")
    x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device="cuda", requires_grad=True)
    w = torch.tensor([2., 1., -1.], device="cuda", requires_grad=True)
    y = weighted_sum(x, w)
    y.backward(torch.tensor([1., -2.], device="cuda"))
    assert x.grad is not None and w.grad is not None
    assert y.tolist() == [1., 7.] and w.grad.tolist() == [-7., -8., -9.]
    assert x.grad.tolist() == [[2., 1., -1.], [-4., -2., 2.]]
    print("y =", y.tolist(), "dx =", x.grad.tolist(), "dw =", w.grad.tolist())

    # 先测整块，再测行列都不能整除、跨多块以及多维输入的情况。
    torch.manual_seed(42)
    for shape in [(16, 64), (35, 131), (2, 17, 257), (128, 1024)]:
        x = torch.randn(shape, device="cuda", requires_grad=True)
        w = torch.randn(shape[-1], device="cuda", requires_grad=True)
        dy = torch.randn(shape[:-1], device="cuda")
        actual = weighted_sum(x, w)
        expected = weighted_sum_pytorch(x, w)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
        grads = torch.autograd.grad(actual, (x, w), dy)
        ref = torch.autograd.grad(expected, (x, w), dy)
        torch.testing.assert_close(grads, ref, rtol=1e-4, atol=2e-5)
        print(f"PASS {shape}: output, dx, dw")


if __name__ == "__main__":
    main()
