"""§4.2.2–3：四种单头因果 Attention，B=1。耗时为 do_bench 中位数，单位 ms。

uv run python -m cs336_systems.benchmark_flash_attention
uv run python -m cs336_systems.benchmark_flash_attention --full --csv flash.csv
uv run python -m cs336_systems.benchmark_flash_attention --seq-len 512 2048 --versions A C D
"""

import argparse
import csv
import gc
import math
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import torch
import triton
from triton.testing import do_bench

from cs336_systems.flash_attention import FlashAttentionFullTriton, FlashAttentionPyTorch, FlashAttentionTriton

MIB = 1024**2
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def regular_attention(q, k, v, is_causal=True):
    """显式构造 S 和 P，避免 SDPA 自动选择 FlashAttention。"""
    scores = (q @ k.transpose(-2, -1)) * (1 / math.sqrt(q.size(-1)))
    if is_causal:
        rows = torch.arange(q.size(-2), device=q.device)
        cols = torch.arange(k.size(-2), device=q.device)
        scores.masked_fill_(cols[None, :] > rows[:, None], -torch.inf)
    return scores.softmax(dim=-1) @ v


VERSIONS = {
    "A": regular_attention,              # 普通 PyTorch + autograd
    "B": FlashAttentionPyTorch.apply,     # PyTorch 分块 + 编译反向
    "C": FlashAttentionTriton.apply,      # Triton 前向 + 编译反向
    "D": FlashAttentionFullTriton.apply,  # Triton 前向 + 分块 Triton 反向
}


@dataclass
class Result:
    gpu: str
    version: str
    seq_len: int
    d_model: int
    dtype: str
    warmup_ms: int
    rep_ms: int
    memory_fraction: float
    batch: int = 1
    causal: bool = True
    torch_version: str = str(torch.__version__)
    triton_version: str = triton.__version__
    status: str = "OK"
    forward_ms: float | None = None
    backward_ms: float | None = None
    total_ms: float | None = None
    peak_mib: float | None = None
    extra_peak_mib: float | None = None
    max_output_error: float | None = None
    max_grad_error: float | None = None
    speedup_vs_a: float | None = None
    backward_speedup_vs_c: float | None = None
    error: str = ""


def reference(inputs, do):
    """独立的 FP32 对照。放在计时外，结果移到 CPU 以免影响 GPU 峰值。"""
    xs = tuple(x.detach().float().requires_grad_() for x in inputs)
    out = regular_attention(*xs)
    grads = torch.autograd.grad(out, xs, do.float())
    return [t.detach().cpu() for t in (out, *grads)]


def check(result, values, ref):
    actual = [x.detach().float().cpu() for x in values]
    errors = [(x - y).abs().max().item() for x, y in zip(actual, ref, strict=True)]
    result.max_output_error, result.max_grad_error = errors[0], max(errors[1:])
    # BF16 梯度的舍入误差随梯度尺度变化，绝对误差和相对误差同时检查。
    atol, rtol = {"fp32": (1e-4, 1e-4), "fp16": (0.01, 0.01), "bf16": (0.05, 0.05)}[result.dtype]
    for x, y in zip(actual, ref, strict=True):
        torch.testing.assert_close(x, y, atol=atol, rtol=rtol)


def measure(result, inputs, do, ref):
    attention = VERSIONS[result.version]
    q, k, v = inputs

    def forward():
        return attention(q, k, v, True)

    def train_step():
        # 每次重建图，算完即释放。autograd.grad 不会在叶子张量上累积 .grad。
        y = forward()
        return y, *torch.autograd.grad(y, inputs, do)

    def bench(fn):
        return do_bench(fn, warmup=result.warmup_ms, rep=result.rep_ms, return_mode="median")

    phase = "forward"
    try:
        # 保持 grad mode 开启，前向包含训练需要的保存操作。首次 JIT 不计时。
        result.forward_ms = bench(forward)
        phase = "backward"
        y = forward()
        # 复用一次前向的图，仅测反向。do_bench 在计时前会先调用 fn 并同步。
        result.backward_ms = bench(lambda y=y: torch.autograd.grad(y, inputs, do, retain_graph=True))
        del y

        phase = "total"
        result.total_ms = bench(train_step)
        # 单独测量一次完整训练计算的峰值，排除 do_bench 清理 L2 用的缓存。
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        values = train_step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        result.peak_mib = peak / MIB
        result.extra_peak_mib = (peak - baseline) / MIB
        if ref is not None:
            check(result, values, ref)
        elif not all(torch.isfinite(t).all().item() for t in values):
            raise AssertionError("Non-finite output or gradient")
    except torch.cuda.OutOfMemoryError as exc:
        # 已测出的阶段保留，失败项留空。主动设置的进程上限与真实显存耗尽分列。
        capped = result.memory_fraction < 1 and "allowed" in str(exc).lower()
        result.status = f"{'LIMIT' if capped else 'OOM'}-{phase}"
        result.error = str(exc).splitlines()[0]
    except AssertionError as exc:
        result.status = "CHECK-FAILED"
        result.error = str(exc)[:500]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="讲义全网格：128–65536，d=16–128，BF16/FP32")
    parser.add_argument("--versions", nargs="+", choices=list(VERSIONS), default=list(VERSIONS))
    parser.add_argument("--seq-len", type=int, nargs="+")
    parser.add_argument("--d-model", type=int, nargs="+", choices=(16, 32, 64, 128))
    parser.add_argument("--dtype", nargs="+", choices=list(DTYPES), default=["fp32", "bf16"])
    parser.add_argument("--warmup-ms", type=int, default=25)
    parser.add_argument("--rep-ms", type=int, default=100)
    parser.add_argument("--max-b-seq", type=int, default=1024, help="分块 Python 循环极慢，超过此长度的 B 明确标记 SKIP")
    parser.add_argument("--check-up-to", type=int, default=1024, help="此长度内对照 FP32 输出和梯度，其他长度检查有限值")
    parser.add_argument("--memory-fraction", type=float, default=0.999 if sys.platform == "win32" else 1.0)
    parser.add_argument("--csv", type=Path, help="逐行保存结果，拒绝覆盖已有文件")
    args = parser.parse_args()
    args.seq_len = args.seq_len or ([2**i for i in range(7, 17)] if args.full else [128, 512])
    args.d_model = args.d_model or ([16, 32, 64, 128] if args.full else [64])
    if min(*args.seq_len, args.warmup_ms, args.rep_ms) < 1 or min(args.max_b_seq, args.check_up_to) < 0:
        parser.error("长度与计时参数须为正，检查上限必须非负")
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction 必须在 (0, 1] 内")
    if args.csv and args.csv.exists():
        parser.error(f"文件已存在：{args.csv}")
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")
    if args.memory_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    gpu = torch.cuda.get_device_name()
    print(f"{gpu} | torch {torch.__version__} | triton {triton.__version__} | batch=1, causal, median ms")
    print("ver dtype       N    D   forward  backward     total  extra MiB  status")
    failed = False
    with (args.csv.open("x", newline="", encoding="utf-8") if args.csv else nullcontext()) as file:
        writer = csv.DictWriter(file, fieldnames=list(Result.__dataclass_fields__)) if file else None
        if writer:
            writer.writeheader()
        for dtype, d in product(args.dtype, args.d_model):
            # 避免跨精度和维度扫参触发 Dynamo 重编译上限。编译开销不进入计时。
            torch.compiler.reset()
            for n in args.seq_len:
                torch.manual_seed(42)
                inputs = tuple(torch.randn(1, n, d, device="cuda", dtype=DTYPES[dtype], requires_grad=True) for _ in range(3))
                do = torch.randn_like(inputs[0])
                ref = reference(inputs, do) if n <= args.check_up_to else None
                baseline_ms = compiled_ms = None
                for version in sorted(set(args.versions)):
                    result = Result(gpu, version, n, d, dtype, args.warmup_ms, args.rep_ms, args.memory_fraction)
                    if version == "B" and n > args.max_b_seq:
                        result.status = "SKIP-B"
                    else:
                        measure(result, inputs, do, ref)
                    if result.status != "OK":
                        gc.collect()
                        torch.cuda.empty_cache()
                        failed |= result.status == "CHECK-FAILED"
                    else:
                        if version == "A":
                            baseline_ms = result.total_ms
                        if version == "C":
                            compiled_ms = result.backward_ms
                        if baseline_ms and result.total_ms:
                            result.speedup_vs_a = baseline_ms / result.total_ms
                        if version == "D" and compiled_ms and result.backward_ms:
                            result.backward_speedup_vs_c = compiled_ms / result.backward_ms
                    nums = (result.forward_ms, result.backward_ms, result.total_ms, result.extra_peak_mib)
                    values = " ".join(f"{x:9.4f}" if x is not None else "        -" for x in nums)
                    print(f"{version:3} {dtype:5} {n:7} {d:4} {values}  {result.status}", flush=True)
                    if result.status == "CHECK-FAILED":
                        print(result.error, file=sys.stderr)
                    if writer and file:
                        writer.writerow(asdict(result))
                        file.flush()
                del inputs, do, ref
    if failed:
        raise SystemExit("Correctness check failed, see above")


if __name__ == "__main__":
    main()
