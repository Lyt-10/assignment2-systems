"""§5 单机通信与 DDP 计时，§6 优化器状态分片，§7 FSDP。脚本自行启动进程。

uv run --no-sync python -m cs336_systems.benchmark_distributed all-reduce --world-size 2 4 --sizes-mb 1 10
uv run --no-sync python -m cs336_systems.benchmark_distributed ddp --size tiny --impl naive flat overlap
uv run --no-sync python -m cs336_systems.benchmark_distributed ddp --impl overlap --optimizer adamw sharded-adamw --profile-memory
uv run --no-sync python -m cs336_systems.benchmark_distributed ddp --impl fsdp --compute-dtype bf16 --profile-memory
"""

import argparse
import csv
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from torch.multiprocessing.spawn import spawn

from cs336_systems.benchmark import SIZES, VOCAB_SIZE, timestamp
from cs336_systems.ddp import FlatDDP, NaiveDDP, OverlapDDP
from cs336_systems.fsdp import FSDP
from cs336_systems.sharded_optimizer import ShardedOptimizer

DDP_IMPLS = {"naive": NaiveDDP, "flat": FlatDDP, "overlap": OverlapDDP, "fsdp": FSDP}
COMPUTE_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    common.add_argument("--world-size", type=int, nargs="+", default=[2], help="单机进程数，可依次测多组")
    common.add_argument("--warmup", type=int, default=5)
    common.add_argument("--csv", type=Path, help="只由 rank 0 写入，不覆盖已有文件")

    comm = modes.add_parser("all-reduce", parents=[common], help="FP32 SUM 通信耗时与带宽")
    comm.add_argument("--sizes-mb", type=int, nargs="+", default=[1, 10, 100], help="十进制 MB，1 GB 填 1000")
    comm.add_argument("--steps", type=int, default=20)
    train = modes.add_parser("ddp", parents=[common], help="Transformer 训练整步耗时与反向结束后的同步耗时")
    train.add_argument("--impl", choices=DDP_IMPLS, nargs="+", default=["naive"], help="依次运行指定的 DDP 版本")
    train.add_argument("--compute-dtype", choices=COMPUTE_DTYPES, default="fp32", help="FSDP 计算与权重通信精度，主权重仍为 FP32")
    train.add_argument("--size", choices=SIZES, default="tiny")
    train.add_argument("--layers", type=int, help="只覆盖模型层数，保留所选规模的隐藏维度和头数")
    train.add_argument("--local-batch-size", type=int, default=2, help="每个 rank 分到的样本数")
    train.add_argument("--seq-len", type=int)
    train.add_argument("--optimizer", choices=["adamw", "sharded-adamw", "sgd"], nargs="+", default=["adamw"])
    train.add_argument("--profile-memory", action="store_true", help="在预热前额外跑一步，记录初始化和首次更新前后的内存")
    train.add_argument("--steps", type=int, default=10)
    train.add_argument("--nvtx", action="store_true", help="为 Nsight Systems 标记各 rank 的训练阶段")
    args = parser.parse_args()

    if min(args.world_size) < 2 or args.steps < 1 or args.warmup < 0:
        parser.error("world-size >= 2, steps >= 1, warmup >= 0")
    if args.mode == "all-reduce":
        if min(args.sizes_mb) < 1:
            parser.error("sizes-mb must be positive")
    else:
        if "fsdp" in args.impl and "sharded-adamw" in args.optimizer:
            parser.error("FSDP already shards parameters. Use --optimizer adamw or sgd.")
        if args.compute_dtype != "fp32" and any(impl != "fsdp" for impl in args.impl):
            parser.error("Mixed precision in this benchmark requires --impl fsdp.")
        if args.layers is None:
            args.layers = SIZES[args.size][2]
        if args.seq_len is None:
            args.seq_len = 128 if args.size == "tiny" else 512
        if min(args.local_batch_size, args.seq_len, args.layers) < 1:
            parser.error("local-batch-size, seq-len and layers must be positive")
        if args.nvtx and args.device != "cuda":
            parser.error("--nvtx requires --device cuda")
    if args.device == "cuda":
        if not dist.is_nccl_available() or torch.cuda.device_count() < max(args.world_size):
            parser.error("CUDA requires NCCL and one visible GPU per rank. Use --device cpu for Gloo.")
        if args.mode == "ddp" and args.compute_dtype == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("This device does not support native BF16.")
    if args.csv and (args.csv.exists() or not args.csv.parent.is_dir()):
        parser.error("Choose a new CSV filename in an existing directory.")
    return args


def save_result(args, **metrics):
    """每个配置一行，保留各 rank 的原始计时，方便复查进程之间的差异。"""
    if args.csv is None:
        return
    row = dict(mode=args.mode, backend=dist.get_backend(), world_size=dist.get_world_size(),
               device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
               torch_version=torch.__version__, dtype=getattr(args, "compute_dtype", "fp32"), warmup=args.warmup, steps=args.steps, **metrics)
    with args.csv.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def measure_all_reduce(args, size_mb: int):
    # 重复对全零张量做 SUM，避免同一张量反复求和导致 FP32 溢出。
    data = torch.zeros(size_mb * 1_000_000 // 4, dtype=torch.float32, device=args.device)
    samples = []
    for i in range(args.warmup + args.steps):
        dist.barrier()  # 让所有 rank 就绪，屏障本身不进入计时区间。
        start = timestamp(args.device)
        dist.all_reduce(data, op=dist.ReduceOp.SUM)
        end = timestamp(args.device)  # CUDA 下先等设备完成，再读 CPU 时钟。
        if i >= args.warmup:
            samples.append((end - start) * 1000)

    # 在计时结束后只收集一次。行代表 rank，列代表同一次通信。
    world = dist.get_world_size()
    by_rank: list[list[float]] = [[] for _ in range(world)]
    dist.all_gather_object(by_rank, samples)
    if dist.get_rank() != 0:
        return
    slowest = [max(times) for times in zip(*by_rank, strict=True)]
    median_ms = statistics.median(slowest)
    alg_bw = size_mb / median_ms  # MB/ms = GB/s
    bus_bw = alg_bw * 2 * (world - 1) / world
    print(f"{world:5}  {size_mb:7}  {median_ms:10.3f}  {statistics.mean(slowest):10.3f}  "
          f"{alg_bw:10.3f}  {bus_bw:10.3f}", flush=True)
    save_result(args, size_mb=size_mb, median_ms=median_ms, mean_ms=statistics.mean(slowest),
                std_ms=statistics.pstdev(slowest), alg_GB_per_s=alg_bw, bus_GB_per_s=bus_bw, rank_ms=json.dumps(by_rank))


def memory_snapshot(model, optimizer, device: str) -> dict[str, float]:
    """按 MiB 统计当前张量。CUDA 另记当前分配量及从上个采样点起的阶段峰值。"""
    mib = 2**20
    snapshot = {
        "weights": sum(p.nbytes for p in model.parameters()) / mib,
        "grads": sum(p.grad.nbytes for p in model.parameters() if p.grad is not None) / mib,
        "state": sum(v.nbytes for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v)) / mib,
    }
    if device == "cuda":
        torch.cuda.synchronize()
        snapshot["allocated"] = torch.cuda.memory_allocated() / mib
        snapshot["peak"] = torch.cuda.max_memory_allocated() / mib
        torch.cuda.reset_peak_memory_stats()
    return snapshot


def report_memory(by_rank):
    """保留各 rank 数据，方便检查大参数张量导致的分片不均。"""
    if not by_rank[0]:
        return {}
    print("First step (MiB) | rank | weights | grads | state | CUDA allocated | CUDA phase peak")
    for rank, stages in enumerate(by_rank):
        for stage, snap in stages.items():
            cuda = f"{snap['allocated']:14.2f} | {snap['peak']:15.2f}" if "peak" in snap else "           n/a |             n/a"
            print(f"{stage:16} | {rank:4} | {snap['weights']:7.2f} | {snap['grads']:5.2f} | {snap['state']:5.2f} | {cuda}")
    summary = {"rank_memory_mib": json.dumps(by_rank)}
    for stage in by_rank[0]:
        for key in by_rank[0][stage]:
            summary[f"{stage}_{key}_max_mib"] = max(stages[stage][key] for stages in by_rank)
    return summary


def measure_ddp(args, impl: str, optimizer_name: str):
    rank, world = dist.get_rank(), dist.get_world_size()
    d_model, d_ff, _, heads = SIZES[args.size]
    # 每个版本都重建同样的模型、数据和优化器，防止上一个版本的参数或钩子影响下一次测量。
    torch.manual_seed(42 + rank)
    if args.profile_memory and args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.device(args.device):
        base = BasicsTransformerLM(vocab_size=VOCAB_SIZE, context_length=args.seq_len, d_model=d_model,
                                   num_layers=args.layers, num_heads=heads, d_ff=d_ff)
    # 分片会改变 base 中的大矩阵形状，先记录原模型规模，另存每个 rank 的实际参数量。
    total_params = base.get_num_params()
    compute_dtype = COMPUTE_DTYPES[args.compute_dtype]
    if impl == "fsdp":
        model = FSDP(base, compute_dtype=compute_dtype, nvtx=args.nvtx)
    else:
        model = DDP_IMPLS[impl](base)
    local_params = sum(p.numel() for p in model.parameters())
    if args.device == "cuda":
        # 按本地 FP32 主权重和梯度估算，不含激活、FSDP 临时收集的权重和工作空间。
        # FlatDDP 打包时还要同时容纳一整份扁平梯度。
        # 分片时按理想均分估算下限，完整张量的实际分配可能略有偏差。
        state_copies = {"adamw": 2, "sharded-adamw": 2 / world, "sgd": 0}[optimizer_name]
        copies = 2 + state_copies + int(impl == "flat")
        minimum = local_params * 4 * copies / 2**30
        total = torch.cuda.get_device_properties(rank).total_memory / 2**30
        if rank == 0:
            print(f"{impl} FP32 master weights + grads + {optimizer_name}: estimated {minimum:.2f} GiB per GPU before temporaries", flush=True)
        if minimum > total:
            raise RuntimeError(f"Rank {rank} needs at least {minimum:.2f} GiB, but the GPU has {total:.2f} GiB. "
                               "Reduce --layers or choose a smaller --size.")
    if optimizer_name == "adamw":
        optimizer = AdamW(model.parameters())
    elif optimizer_name == "sharded-adamw":
        optimizer = ShardedOptimizer(model.parameters(), AdamW)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    memory = {}
    if args.profile_memory:
        memory["init"] = memory_snapshot(model, optimizer, args.device)

    # 每个进程用相同种子生成全局 batch，再各取不同的行。数据生成不计时。
    batch = args.local_batch_size * world
    torch.manual_seed(123)
    tokens = torch.randint(VOCAB_SIZE, (batch, args.seq_len + 1), device=args.device)
    local = tokens.chunk(world, dim=0)[rank]
    x, y = local[:, :-1].contiguous(), local[:, 1:].contiguous()

    mark = torch.cuda.nvtx.range if args.nvtx else nullcontext
    sync_events = None
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        sync_events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    samples = []
    # AdamW 的 m、v 在第一次 step 时创建。单独采样这一步，避免统计操作污染正式计时。
    for i in range(-1 if args.profile_memory else 0, args.warmup + args.steps):
        dist.barrier()
        phase = "memory" if i < 0 else "warmup" if i < args.warmup else "step"
        with mark(f"{impl}/rank{rank}/{phase} {i}"):
            start = timestamp(args.device)
            optimizer.zero_grad(set_to_none=True)
            with mark("forward + loss"):
                loss = cross_entropy(model(x).float(), y)
            with mark("backward"):
                loss.backward()

            # 此处不能做全设备同步，否则 NCCL 会提前完成，测不到反向结束后的剩余等待。
            with mark("finish_gradient_synchronization"):
                if sync_events is not None:
                    sync_events[0].record()
                cpu_start = time.perf_counter()
                model.finish_gradient_synchronization()
                cpu_sync_ms = (time.perf_counter() - cpu_start) * 1000
                if sync_events is not None:
                    sync_events[1].record()
            if i < 0:
                memory["before_step"] = memory_snapshot(model, optimizer, args.device)
            with mark("optimizer.step"):
                optimizer.step()
            end = timestamp(args.device)
            if i < 0:
                memory["after_step"] = memory_snapshot(model, optimizer, args.device)
        if i >= args.warmup:
            # 整步结束后才读取事件。重叠版只能测到尚未被反向计算掩盖的同步时间。
            sync_ms = cpu_sync_ms if sync_events is None else sync_events[0].elapsed_time(sync_events[1])
            samples.append(((end - start) * 1000, sync_ms))

    peak_bytes = torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
    results: list[tuple[list[tuple[float, float]], int, dict]] = [([], 0, {}) for _ in range(world)]
    dist.all_gather_object(results, (samples, peak_bytes, memory))
    if rank != 0:
        return
    by_rank, peaks, memory_by_rank = zip(*results, strict=True)
    peak_gib = max(peaks) / 2**30 if args.device == "cuda" else None
    # 每轮取整步最慢的 rank，并使用同一个 rank 的同步耗时，避免拼接两条时间线。
    paired = [max(times, key=lambda t: t[0]) for times in zip(*by_rank, strict=True)]
    steps, syncs = zip(*paired, strict=True)
    pct = 100 * sum(syncs) / sum(steps)
    calls = model.last_reductions
    gathers = model.last_all_gathers if isinstance(model, FSDP) else 0
    scatters = model.last_reduce_scatters if isinstance(model, FSDP) else 0
    print(f"{impl} | {world} ranks | {args.size} x {args.layers} layers | {total_params:,} params ({local_params:,} local) | {optimizer_name} | "
          f"global B={batch} T={args.seq_len} | {calls} reductions/step", flush=True)
    if isinstance(model, FSDP):
        print(f"per step: {gathers} All-Gather | {scatters} Reduce-Scatter | {calls - scatters} All-Reduce", flush=True)
    print(f"mean step={statistics.mean(steps):.3f} ms | mean post-backward sync={statistics.mean(syncs):.3f} ms "
          f"({pct:.2f}%)", flush=True)
    if peak_gib is not None:
        print(f"peak allocated across ranks (max)={peak_gib:.2f} GiB", flush=True)
    memory_metrics = report_memory(memory_by_rank)
    save_result(args, impl=impl, size=args.size, layers=args.layers, parameters=total_params, local_params=local_params, optimizer=optimizer_name,
                local_batch=args.local_batch_size, global_batch=batch, seq_len=args.seq_len, reductions=calls,
                all_gathers=gathers, reduce_scatters=scatters, all_reduces=calls - scatters,
                peak_allocated_gib=peak_gib, nvtx=args.nvtx, sync_scope="post_backward",
                mean_step_ms=statistics.mean(steps), std_step_ms=statistics.pstdev(steps),
                mean_sync_ms=statistics.mean(syncs), sync_pct=pct, rank_step_sync_ms=json.dumps(by_rank), **memory_metrics)


def worker(rank: int, world: int, args, rendezvous: str):
    if args.device == "cuda":
        torch.cuda.set_device(rank)
    else:
        torch.set_num_threads(1)  # 本机多进程时，避免每个进程都创建一整组 CPU 计算线程。
    backend = "nccl" if args.device == "cuda" else "gloo"
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=world)
    try:
        if args.mode == "all-reduce":
            for size_mb in args.sizes_mb:
                measure_all_reduce(args, size_mb)
        else:
            for impl in args.impl:
                for optimizer_name in args.optimizer:
                    measure_ddp(args, impl, optimizer_name)
    finally:
        dist.destroy_process_group()


def main():
    args = parse_args()
    dtype = getattr(args, "compute_dtype", "fp32")
    print(f"{args.device} | torch {torch.__version__} | {dtype} | warmup={args.warmup} steps={args.steps}", flush=True)
    if args.mode == "all-reduce":
        print("ranks       MB   median_ms     mean_ms   alg_GB/s    bus_GB/s", flush=True)
    for world in args.world_size:
        # 单机进程通过系统临时目录会合，无须固定端口或额外启动 torchrun。
        with TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "store").as_uri()
            spawn(worker, args=(world, args, rendezvous), nprocs=world, join=True)


if __name__ == "__main__":
    main()
