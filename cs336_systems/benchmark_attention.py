"""CS336 §4.1.1、§4.2：单头、无掩码的 FP32 Attention 基准测试。

uv run python -m cs336_systems.benchmark_attention
uv run python -m cs336_systems.benchmark_attention --d-model 64 --seq-len 1024
uv run python -m cs336_systems.benchmark_attention --compare
"""

import argparse
import csv
import gc
import statistics
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import torch
from cs336_basics.model import scaled_dot_product_attention

BATCH = 8
DIMS = (16, 32, 64, 128)
LENGTHS = (256, 1024, 4096, 8192, 16384)
MIB = 1024**2


@dataclass
class Result:
    d_model: int
    seq_len: int
    steps: int
    warmup: int
    batch: int = BATCH
    dtype: str = "float32"
    backend: str = "eager"
    memory_fraction: float = 1.0
    status: str = "OK"
    first_pass_ms: float | None = None
    forward_ms: float | None = None
    backward_ms: float | None = None
    before_backward_mib: float | None = None
    saved_estimate_mib: float | None = None
    peak_mib: float | None = None
    error: str = ""


def run_case(result: Result):
    """一轮新建一张计算图，反传一次以后释放。每组复用相同的 Q、K、V 和上游梯度。"""
    phase = "inputs"
    allocated: int | None = None
    try:
        # 每种形状独立编译。清除 Dynamo 的图缓存，防止多种形状触发重编译上限。
        attention = scaled_dot_product_attention
        if result.backend == "inductor":
            torch.compiler.reset()
            attention = torch.compile(attention, fullgraph=True, dynamic=False)
        torch.manual_seed(42)
        shape = (BATCH, result.seq_len, result.d_model)
        q, k, v = [torch.randn(shape, device="cuda", dtype=torch.float32, requires_grad=True) for _ in range(3)]
        grad_out = torch.randn_like(q)
        forward_ms, backward_ms = [], []
        before, saved = [], []

        for step in range(result.warmup + result.steps):
            phase = "forward"
            # 清空上一轮梯度。每段计时都包含结尾的同步，确保 GPU 做完才停表。
            q.grad = k.grad = v.grad = None
            torch.cuda.synchronize()
            if step == result.warmup:
                torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()

            start = time.perf_counter()
            out = attention(q, k, v)
            torch.cuda.synchronize()
            forward_end = time.perf_counter()

            # 此时计算图仍存活。扣掉基线和输出，只估算前向额外留下的中间数据。
            allocated = torch.cuda.memory_allocated()
            extra = allocated - baseline - out.nbytes
            phase = "backward"
            backward_start = time.perf_counter()
            out.backward(grad_out)
            torch.cuda.synchronize()
            end = time.perf_counter()
            del out

            if step == 0:
                # 首轮可能包含延迟编译和 CUDA 初始化，也可能命中磁盘缓存。
                result.first_pass_ms = (end - start) * 1000
            if step >= result.warmup:
                forward_ms.append((forward_end - start) * 1000)
                backward_ms.append((end - backward_start) * 1000)
                before.append(allocated / MIB)
                saved.append(extra / MIB)

        result.forward_ms = statistics.mean(forward_ms)
        result.backward_ms = statistics.mean(backward_ms)
        result.before_backward_mib = statistics.median(before)
        result.saved_estimate_mib = statistics.median(saved)
        result.peak_mib = torch.cuda.max_memory_allocated() / MIB
    except torch.cuda.OutOfMemoryError as exc:
        # 不把未跑满的样本当作完整实验。返回后释放局部变量，再测下一组。
        result.error = str(exc).splitlines()[0]
        capped = result.memory_fraction < 1 and "allowed" in result.error
        result.status = f"{'LIMIT' if capped else 'OOM'}-{phase}"
        if phase == "backward" and allocated is not None:
            result.before_backward_mib = allocated / MIB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d-model", type=int, nargs="+", default=DIMS)
    parser.add_argument("--seq-len", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compile", action="store_true", help="只测 torch.compile 后的 Attention")
    modes.add_argument("--compare", action="store_true", help="按相同输入依次测 eager 和 torch.compile")
    parser.add_argument("--memory-fraction", type=float, default=0.999 if sys.platform == "win32" else 1.0,
                        help="进程显存预算占比，Windows 默认 0.999，避免过量借用共享内存。1 表示不另设限制")
    parser.add_argument("--csv", type=Path, help="可选，指定一个尚不存在的 CSV 文件")
    args = parser.parse_args()
    if min(*args.d_model, *args.seq_len, args.steps, args.warmup) < 1:
        parser.error("dimensions, lengths, warmup and steps must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this benchmark")
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be in (0, 1]")
    if args.csv and (args.csv.exists() or not args.csv.parent.is_dir()):
        parser.error("--csv needs a new file in an existing directory")

    print(f"{torch.cuda.get_device_name()} | torch {torch.__version__} | FP32 | batch={BATCH} | single head | no mask")
    capacity = torch.cuda.get_device_properties(0).total_memory / MIB
    print(f"Device capacity: {capacity:.0f} MiB")
    if args.memory_fraction < 1:
        # Windows 下 1.0 可能仍允许张量分配量超过专用显存，导致大量系统内存换页。
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        print(f"Allocator budget: {capacity * args.memory_fraction:.1f} MiB (LIMIT indicates an OOM under this budget)")
    print(f"warmup={args.warmup}  steps={args.steps}  times=mean (ms)  memory=MiB")
    backends = ("eager", "inductor") if args.compare else ("inductor" if args.compile else "eager",)
    print("   D      T  backend    first_ms    fwd_ms    bwd_ms     pre_bwd   saved_est       peak  status")
    with (args.csv.open("x", newline="", encoding="utf-8-sig") if args.csv else nullcontext()) as file:
        writer = csv.DictWriter(file, fieldnames=list(Result.__dataclass_fields__)) if file else None
        if writer:
            writer.writeheader()
        for d, length, backend in product(args.d_model, args.seq_len, backends):
            gc.collect()
            torch.cuda.empty_cache()
            result = Result(d, length, args.steps, args.warmup, backend=backend, memory_fraction=args.memory_fraction)
            run_case(result)
            values = [result.first_pass_ms, result.forward_ms, result.backward_ms, result.before_backward_mib,
                      result.saved_estimate_mib, result.peak_mib]
            numbers = " ".join(f"{v:{width}.3f}" if v is not None else "-".rjust(width)
                               for v, width in zip(values, (10, 9, 9, 11, 11, 10), strict=True))
            print(f"{d:4} {length:6}  {backend:8} {numbers}  {result.status}", flush=True)
            if writer and file:
                writer.writerow(asdict(result))
                file.flush()


if __name__ == "__main__":
    main()
