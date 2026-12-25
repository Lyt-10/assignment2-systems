"""CS336 §2.1.3–2.1.6、§4.2 训练计时、性能分析与整模型编译对照。"""

import argparse
import math
import statistics
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from cs336_basics import model as basics_model
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy, softmax
from cs336_basics.optimizer import AdamW
from einops import einsum

# 每行从左到右是隐藏维度、前馈层维度、层数、注意力头数。
# tiny 专门给笔记本使用，其余五行来自讲义表 1。
SIZES = {
    "tiny":   (128, 512, 2, 4),
    "small":  (768, 3072, 12, 12),
    "medium": (1024, 4096, 24, 16),
    "large":  (1280, 5120, 36, 20),
    "xl":     (2560, 10240, 32, 32),
    "10B":    (4608, 12288, 50, 36),
}
VOCAB_SIZE = 10_000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SIZES, default="tiny")
    parser.add_argument("--layers", type=int, help="覆盖预设层数")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32",
                        help="默认 FP32，选择 bf16 时在前向和损失计算中启用自动混合精度")
    parser.add_argument("--mode", choices=["forward", "forward-backward", "train", "split"], default="train")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--compile", action="store_true", help="用 torch.compile 编译完整 Transformer，损失和 AdamW 保持原样")
    parser.add_argument("--nvtx", action="store_true", help="在 Nsight Systems 中标记训练阶段和注意力计算")
    parser.add_argument("--memory-snapshot", type=Path, metavar="PATH",
                        help="保存预热后 CUDA 显存分配与释放记录，供 PyTorch Memory Visualizer 查看")
    args = parser.parse_args()

    if args.batch_size is None:
        args.batch_size = 2 if args.size == "tiny" else 4
    if args.seq_len is None:
        args.seq_len = 128 if args.size == "tiny" else 512
    if args.layers is None:
        args.layers = SIZES[args.size][2]
    if min(args.layers, args.batch_size, args.seq_len, args.steps) < 1 or args.warmup < 0:
        parser.error("layers, batch-size, seq-len and steps must be positive. warmup must be >= 0.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check your PyTorch environment or pass --device cpu.")
    if args.device == "cuda" and args.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("This GPU lacks native BF16 support. Use --precision fp32.")
    if args.nvtx and args.device != "cuda":
        parser.error("--nvtx requires --device cuda.")
    if args.memory_snapshot is not None:
        if args.device != "cuda":
            parser.error("--memory-snapshot requires --device cuda.")
        if not args.memory_snapshot.parent.is_dir() or args.memory_snapshot.is_dir():
            parser.error("--memory-snapshot expects a file path in an existing directory.")
        if args.memory_snapshot.exists():
            parser.error("Snapshot already exists. Choose a new output filename.")
    return args


@contextmanager
def record_memory(path: Path):
    """只记录正式测量区间。即使训练或写文件失败，也要关闭记录。"""
    torch.cuda.memory._record_memory_history(stacks="python", max_entries=1_000_000, clear_history=True)
    try:
        yield
        torch.cuda.memory._dump_snapshot(str(path))
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)
    print(f"Memory snapshot: {path.resolve()}")


def annotated_attention(Q, K, V, mask=None):
    """沿用 cs336_basics.model 的计算顺序，仅在分析时给各个操作加标签。"""
    with torch.cuda.nvtx.range("attention"):
        with torch.cuda.nvtx.range("QK"):
            scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(K.shape[-1])
        if mask is not None:
            with torch.cuda.nvtx.range("mask"):
                scores = torch.where(mask, scores, float("-inf"))
        with torch.cuda.nvtx.range("softmax"):
            weights = softmax(scores, dim=-1)
        with torch.cuda.nvtx.range("PV"):
            return einsum(weights, V, "... query key, ... key d_v ->  ... query d_v")


def timestamp(device):
    # CPU 提交 GPU 任务后可以立即返回。等 GPU 完成，才读秒表。
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def run_step(
    model, optimizer, x, y, mode, device,
    mark: Callable[[str], AbstractContextManager] = nullcontext,
    precision: str = "fp32",
) -> dict[str, float]:
    """返回这一轮的耗时，单位是秒。split 模式额外在阶段之间等待 GPU。"""
    phase_ends: dict[str, float] = {}
    # 每步单独进入 autocast，让更新后的参数在下一步重新参与转换。
    amp = torch.autocast(device_type=device, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    start = timestamp(device)
    if mode == "forward":
        with torch.no_grad(), mark("forward"), amp:
            model(x)
        return {"forward": timestamp(device) - start}

    # PyTorch 默认累加梯度，每轮训练前清掉上一轮的梯度。
    with mark("zero_grad"):
        model.zero_grad(set_to_none=True)
    if mode == "split":
        phase_ends["zero_grad"] = timestamp(device)

    with amp:
        with mark("forward"):
            logits = model(x)          # [B, T, V]，每个位置给出 V 个分数
        if mode == "split":
            phase_ends["forward"] = timestamp(device)
        with mark("loss"):
            loss = cross_entropy(logits, y)  # 标量，平均每个位置的预测损失

    # 反向传播和 AdamW 在 autocast 外执行，参数本身始终保持 FP32。
    if mode == "split":
        phase_ends["loss"] = timestamp(device)
    with mark("backward"):
        loss.backward()                # 填充各个参数的 .grad
    if mode == "split":
        phase_ends["backward"] = timestamp(device)
    if optimizer is not None:
        with mark("adamw"):
            optimizer.step()           # 只有 train 和 split 更新权重
    end = timestamp(device)

    if mode != "split":
        return {mode: end - start}

    # 字典保留插入顺序，每一段的耗时等于本段结束时间减去上一段结束时间。
    phase_ends["adamw"] = end
    durations = {}
    previous = start
    for phase, finished in phase_ends.items():
        durations[phase] = finished - previous
        previous = finished
    return durations


def main():
    args = parse_args()
    torch.manual_seed(42)
    d_model, d_ff, _, heads = SIZES[args.size]
    # 直接在目标设备创建参数，避免先在 CPU 上另存一份大模型。
    with torch.device(args.device):
        model = BasicsTransformerLM(
            vocab_size=VOCAB_SIZE, context_length=args.seq_len, d_model=d_model,
            num_layers=args.layers, num_heads=heads, d_ff=d_ff,
        )
    model.train(args.mode != "forward")
    if args.compile:
        # nn.Module.compile 原地编译 __call__，保留模型对象、参数和辅助方法。
        model.compile(fullgraph=True, dynamic=False)
    optimizer = AdamW(model.parameters()) if args.mode in ("train", "split") else None

    # 固定一批随机数据，避免把生成数据的时间算入训练时间。
    tokens = torch.randint(VOCAB_SIZE, (args.batch_size, args.seq_len + 1), device=args.device)
    x = tokens[:, :-1].contiguous()
    y = tokens[:, 1:].contiguous()

    hardware = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    precision_label = "BF16 autocast" if args.precision == "bf16" else "FP32"
    print(f"{hardware} | torch {torch.__version__} | {precision_label} | {model.get_num_params():,} parameters")
    print(f"{args.size} layers={args.layers} B={args.batch_size} T={args.seq_len} "
          f"mode={args.mode} backend={'inductor' if args.compile else 'eager'} warmup={args.warmup} steps={args.steps}", flush=True)
    if args.compile and not args.warmup:
        print("Warning: with --warmup 0 the first measured step includes lazy compilation.")
    if args.compile and args.nvtx:
        print("Compiled model: outer NVTX ranges only, without Python markers inside attention.")

    # nullcontext 让普通计时跳过 NVTX。退出 with 时自动恢复原始注意力函数。
    mark = torch.cuda.nvtx.range if args.nvtx else nullcontext
    attention_patch = (
        patch.object(basics_model, "scaled_dot_product_attention", annotated_attention)
        if args.nvtx and not args.compile else nullcontext()
    )
    with attention_patch:
        with mark("warmup"):
            for i in range(args.warmup):
                warmup = run_step(model, optimizer, x, y, args.mode, args.device, mark, args.precision)
                if i == 0:
                    print(f"first warmup = {sum(warmup.values()) * 1000:.3f} ms (excluded from mean)", flush=True)

        if args.device == "cuda":
            # 重置峰值计数，预热建立的参数和优化器状态仍然占用显存。
            torch.cuda.reset_peak_memory_stats()
        samples = []
        history = record_memory(args.memory_snapshot) if args.memory_snapshot is not None else nullcontext()
        # nsys 可以用 measure 作为采集开关，跳过模型初始化和预热。
        with history, mark("measure"):
            for _ in range(args.steps):
                with mark("step"):
                    samples.append(run_step(model, optimizer, x, y, args.mode, args.device, mark, args.precision))

    # 所有打印都放在计时区间外。perf_counter 返回秒，乘 1000 换成毫秒。
    for phase in samples[0]:
        ms = [sample[phase] * 1000 for sample in samples]
        print(f"{phase:>16}  mean={statistics.mean(ms):.3f} ms  std={statistics.pstdev(ms):.3f} ms")
        print(" " * 18 + "samples_ms = " + ", ".join(f"{v:.3f}" for v in ms))
    if args.device == "cuda":
        if args.memory_snapshot is not None:
            # 张量申请的字节数可能小于分配器实际交给它的内存块。
            requested = torch.cuda.memory_stats()["requested_bytes.all.peak"]
            print(f"peak requested = {requested / 1024**2:.1f} MiB")
        print(f"peak allocated = {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")
        print(f"peak reserved  = {torch.cuda.max_memory_reserved() / 1024**2:.1f} MiB")


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("CUDA out of memory. Try --size tiny --batch-size 1 --seq-len 64.") from None
