"""CS336 §3.1–3.2：观察 RMSNorm 保存的张量，对比 Transformer 的激活检查点。

uv run python -m cs336_systems.activation_memory
uv run python -m cs336_systems.activation_memory checkpoint --group-size 2
uv run python -m cs336_systems.activation_memory checkpoint --nested
"""

import argparse
import statistics
import time
from collections.abc import Callable
from functools import partial
from typing import cast

import torch
from cs336_basics.model import RMSNorm, RotaryEmbedding, TransformerBlock
from torch import nn
from torch.utils.checkpoint import checkpoint

MIB = 1024**2
Forward = Callable[[torch.Tensor], torch.Tensor]


def compare_rmsnorm():
    """保持讲义的 FP32 输入大小，编译前后共用输入和参数。"""
    print("\n1. RMSNorm | shape=(4, 512, 2560) | FP32")
    x = torch.randn(4, 512, 2560, device="cuda", requires_grad=True)
    norm = RMSNorm(2560, device="cuda")
    compare(norm, x, norm, torch.compile(norm, fullgraph=True), ("eager", "torch.compile"), verbose=True)


def prefix(hidden: torch.Tensor, blocks: nn.Sequential, n: int) -> torch.Tensor:
    """(a) 从同一输入计算前 n 层，只让第 n 层按普通方式保存内部激活。"""
    if n > 1:
        hidden = cast(torch.Tensor, checkpoint(prefix, hidden, blocks, n - 1, use_reentrant=False))
    return blocks[n - 1](hidden)


def compare_checkpoint(seq_len: int, layers: int, group_size: int, compile_blocks: bool, nested: bool):
    """使用适合 4 GiB 显卡的小模型。各层参数独立，两条路径共用同一套权重。"""
    print(f"\n2. {layers} blocks | shape=(2, {seq_len}, 128) | FP32 | compiled={compile_blocks}")
    with torch.device("cuda"):
        rope = RotaryEmbedding(seq_len, dim=32)
        blocks = nn.Sequential(*[
            TransformerBlock(d_model=128, num_heads=4, d_ff=512, positional_encoder=rope)
            for _ in range(layers)
        ])
        x = torch.randn(2, seq_len, 128, requires_grad=True)
    if compile_blocks:
        for block in blocks:
            block.compile(fullgraph=True)

    if nested:
        # 固定网络和层数，得到只接收输入张量的函数，与普通路径使用相同接口。
        nested_forward = partial(prefix, blocks=blocks, n=layers)
        compare(blocks, x, blocks, nested_forward, ("plain", "nested prefixes"))
        return

    # (b) 每段只保存入口。传入具体的段，避免反传时闭包误用循环的最后一段。
    groups = [blocks[i:i + group_size] for i in range(0, len(blocks), group_size)]

    def checkpointed(hidden):
        for group in groups:
            hidden = checkpoint(group, hidden, use_reentrant=False)
        return hidden

    compare(blocks, x, blocks, checkpointed, ("plain", f"checkpoint (group={group_size})"))


def inspect_saved(forward: Forward, model: nn.Module, x: torch.Tensor, verbose: bool):
    """第一趟只观察保存事件，并把结果复制到 CPU 以便后续校验。"""
    # 转置后的权重可能不再是 Parameter，但底层存储仍与参数相同。
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    storage_ids = {}
    saved_bytes = 0
    count = 0
    empty = 0

    def pack(t):
        nonlocal saved_bytes, count, empty
        ptr = t.untyped_storage().data_ptr()
        count += 1
        # 非重入 checkpoint 会额外保存空的占位张量，不能把它当成一份激活。
        if t.numel() == 0:
            empty += 1
        if ptr not in weights:
            saved_bytes += t.numel() * t.element_size()
        if verbose:
            # 同一个编号表示底层存储相同，多次保存不一定会分配新显存。
            number = storage_ids.setdefault(ptr, len(storage_ids) + 1)
            op = type(t.grad_fn).__name__ if t.grad_fn is not None else "leaf"
            print(f"  save #{count}  storage={number}  {str(tuple(t.shape)):>16}  {t.dtype}  {op}")
        return count, t.detach()

    def unpack(packed):
        index, tensor = packed
        if verbose:
            print(f"  load #{index}")
        return tensor

    # 只统计原始前向。反向重计算产生的临时张量由后面的峰值测量覆盖。
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        y = forward(x)
    # 只在反传期间记录进入各层的顺序。非重入检查点可能在层内提前停止。
    replay = []
    handles = []
    if isinstance(model, nn.Sequential):
        for index, block in enumerate(model, start=1):
            handles.append(block.register_forward_pre_hook(lambda _m, _x, i=index: replay.append(i)))
    try:
        y.sum().backward()
    finally:
        for handle in handles:
            handle.remove()
    if handles:
        order = " ".join(map(str, replay[:24])) or "none"
        print(f"  backward block entries={len(replay)}  order={order}{' ...' if len(replay) > 24 else ''}")
    print(f"  save events={count} (empty={empty})  saved excluding weights={saved_bytes / MIB:.3f} MiB (logical)")

    # 保存输出、输入梯度和每一个参数的梯度，确保显存优化没有改变计算结果。
    result = {"output": y.detach().cpu()}
    for name, t in [("input", x), *model.named_parameters()]:
        if t.grad is None:
            raise RuntimeError(f"Missing gradient: {name}")
        result[f"{name}.grad"] = t.grad.detach().cpu()
    return result


def measure(forward: Forward, model: nn.Module, x: torch.Tensor):
    """第二趟关闭 hooks，独立测量前向结束显存、前反向峰值和耗时。"""
    warmup, steps = 2, 5
    forward_memory, forward_peaks, backward_peaks, times = [], [], [], []
    for step in range(warmup + steps):
        model.zero_grad(set_to_none=True)
        x.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss = forward(x).sum()
        at_forward = torch.cuda.memory_allocated()
        forward_peak = torch.cuda.max_memory_allocated()
        # 清零峰值记录不释放张量，反向峰值包含此刻仍存活的前向数据。
        torch.cuda.reset_peak_memory_stats()
        loss.backward()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        del loss
        if step >= warmup:
            forward_memory.append(at_forward / MIB)
            forward_peaks.append(forward_peak / MIB)
            backward_peaks.append(torch.cuda.max_memory_allocated() / MIB)
            times.append(elapsed)
    print(f"  forward end={statistics.median(forward_memory):.2f} MiB"
          f"  forward peak={max(forward_peaks):.2f} MiB"
          f"  backward peak={max(backward_peaks):.2f} MiB"
          f"  peak allocated={max(max(forward_peaks), max(backward_peaks)):.2f} MiB"
          f"  forward+backward median={statistics.median(times):.3f} ms")


def compare(model, x, baseline, optimized, labels, verbose=False):
    reference = None
    for label, forward in zip(labels, (baseline, optimized), strict=True):
        print(f"[{label}]", flush=True)
        model.zero_grad(set_to_none=True)
        x.grad = None
        result = inspect_saved(forward, model, x, verbose)
        if reference is None:
            reference = result
        else:
            torch.testing.assert_close(result, reference, rtol=1e-4, atol=1e-4)
            print(f"  PASS: output, input gradient and {len(result) - 2} parameter gradients match")
        measure(forward, model, x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", choices=["all", "rmsnorm", "checkpoint"], default="all")
    parser.add_argument("--seq-len", type=int, default=512, help="Transformer 实验的序列长度")
    parser.add_argument("--layers", type=int, default=4, help="Transformer 层数，默认 4")
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--group-size", type=int, default=2, help="非嵌套，每组层数，默认 2")
    strategy.add_argument("--nested", action="store_true", help="递归检查点，重算成本随层数平方增长")
    parser.add_argument("--compile-blocks", action="store_true", help="对两条路径都编译每个 Block")
    args = parser.parse_args()
    if min(args.seq_len, args.layers, args.group_size) < 1:
        parser.error("--seq-len, --layers and --group-size must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for GPU memory measurements.")
    print(f"{torch.cuda.get_device_name()} | torch {torch.__version__}")
    if args.experiment in ("all", "rmsnorm"):
        torch.manual_seed(42)
        compare_rmsnorm()
    if args.experiment in ("all", "checkpoint"):
        torch.manual_seed(42)
        compare_checkpoint(args.seq_len, args.layers, args.group_size, args.compile_blocks, args.nested)


if __name__ == "__main__":
    main()
