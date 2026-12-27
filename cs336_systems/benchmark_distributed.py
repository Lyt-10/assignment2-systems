"""§5.1 单机 All-Reduce 和 §5.2 Naive DDP 训练计时。脚本自行启动进程。

uv run --no-sync python -m cs336_systems.benchmark_distributed all-reduce --world-size 2 4 --sizes-mb 1 10
uv run --no-sync python -m cs336_systems.benchmark_distributed ddp --size tiny
"""

import argparse
import csv
import json
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW

from cs336_systems.benchmark import SIZES, VOCAB_SIZE, timestamp
from cs336_systems.ddp import NaiveDDP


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
    train = modes.add_parser("ddp", parents=[common], help="Transformer 训练整步耗时与梯度同步占比")
    train.add_argument("--size", choices=SIZES, default="tiny")
    train.add_argument("--local-batch-size", type=int, default=2, help="每个 rank 分到的样本数")
    train.add_argument("--seq-len", type=int)
    train.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    train.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    if min(args.world_size) < 2 or args.steps < 1 or args.warmup < 0:
        parser.error("world-size >= 2, steps >= 1, warmup >= 0")
    if args.mode == "all-reduce":
        if min(args.sizes_mb) < 1:
            parser.error("sizes-mb must be positive")
    else:
        if args.seq_len is None:
            args.seq_len = 128 if args.size == "tiny" else 512
        if min(args.local_batch_size, args.seq_len) < 1:
            parser.error("local-batch-size and seq-len must be positive")
    if args.device == "cuda":
        if not dist.is_nccl_available() or torch.cuda.device_count() < max(args.world_size):
            parser.error("CUDA requires NCCL and one visible GPU per rank. Use --device cpu for Gloo.")
    if args.csv and (args.csv.exists() or not args.csv.parent.is_dir()):
        parser.error("Choose a new CSV filename in an existing directory.")
    return args


def save_result(args, **metrics):
    """每个配置一行，保留各 rank 的原始计时，方便复查进程之间的差异。"""
    if args.csv is None:
        return
    row = dict(mode=args.mode, backend=dist.get_backend(), world_size=dist.get_world_size(),
               device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
               torch_version=torch.__version__, dtype="fp32", warmup=args.warmup, steps=args.steps, **metrics)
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


def measure_ddp(args):
    rank, world = dist.get_rank(), dist.get_world_size()
    d_model, d_ff, layers, heads = SIZES[args.size]
    torch.manual_seed(42 + rank)
    with torch.device(args.device):
        base = BasicsTransformerLM(vocab_size=VOCAB_SIZE, context_length=args.seq_len, d_model=d_model,
                                   num_layers=layers, num_heads=heads, d_ff=d_ff)
    if args.device == "cuda":
        # 每卡都有完整权重和梯度。AdamW 还要保留一阶、二阶矩，实际峰值还包括激活等。
        copies = 4 if args.optimizer == "adamw" else 2
        minimum = base.get_num_params() * 4 * copies / 2**30
        total = torch.cuda.get_device_properties(rank).total_memory / 2**30
        if rank == 0:
            print(f"FP32 {args.optimizer} per GPU: at least {minimum:.2f} GiB plus activations and workspace", flush=True)
        if minimum > total:
            raise RuntimeError(f"Rank {rank} needs at least {minimum:.2f} GiB, but the GPU has {total:.2f} GiB. "
                               "Choose a smaller --size or a larger GPU.")
    model = NaiveDDP(base)
    if args.optimizer == "adamw":
        optimizer = AdamW(model.parameters())
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    # 每个进程用相同种子生成全局 batch，再各取不同的行。数据生成不计时。
    batch = args.local_batch_size * world
    torch.manual_seed(123)
    tokens = torch.randint(VOCAB_SIZE, (batch, args.seq_len + 1), device=args.device)
    local = tokens.chunk(world, dim=0)[rank]
    x, y = local[:, :-1].contiguous(), local[:, 1:].contiguous()

    samples = []
    for i in range(args.warmup + args.steps):
        dist.barrier()
        start = timestamp(args.device)
        optimizer.zero_grad(set_to_none=True)
        loss = cross_entropy(model(x), y)
        loss.backward()
        sync_start = timestamp(args.device)
        model.finish_gradient_synchronization()
        sync_end = timestamp(args.device)
        optimizer.step()
        end = timestamp(args.device)
        if i >= args.warmup:
            samples.append(((end - start) * 1000, (sync_end - sync_start) * 1000))

    by_rank: list[list[tuple[float, float]]] = [[] for _ in range(world)]
    dist.all_gather_object(by_rank, samples)
    if rank != 0:
        return
    # 每轮取整步最慢的 rank，并使用同一个 rank 的同步耗时，避免拼接两条时间线。
    paired = [max(times, key=lambda t: t[0]) for times in zip(*by_rank, strict=True)]
    steps, syncs = zip(*paired, strict=True)
    pct = 100 * sum(syncs) / sum(steps)
    calls = sum(p.grad is not None for p in model.parameters())
    print(f"{world} ranks | {args.size} | {base.get_num_params():,} params | {args.optimizer} | "
          f"global B={batch} T={args.seq_len} | {calls} reductions/step", flush=True)
    print(f"mean step={statistics.mean(steps):.3f} ms | mean gradient sync={statistics.mean(syncs):.3f} ms "
          f"({pct:.2f}%)", flush=True)
    save_result(args, size=args.size, parameters=base.get_num_params(), optimizer=args.optimizer,
                local_batch=args.local_batch_size, global_batch=batch, seq_len=args.seq_len, reductions=calls,
                mean_step_ms=statistics.mean(steps), std_step_ms=statistics.pstdev(steps),
                mean_sync_ms=statistics.mean(syncs), sync_pct=pct, rank_step_sync_ms=json.dumps(by_rank))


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
            measure_ddp(args)
    finally:
        dist.destroy_process_group()


def main():
    args = parse_args()
    print(f"{args.device} | torch {torch.__version__} | FP32 | warmup={args.warmup} steps={args.steps}", flush=True)
    if args.mode == "all-reduce":
        print("ranks       MB   median_ms     mean_ms   alg_GB/s    bus_GB/s", flush=True)
    for world in args.world_size:
        # 单机进程通过系统临时目录会合，无须固定端口或额外启动 torchrun。
        with TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "store").as_uri()
            mp.spawn(worker, args=(world, args, rendezvous), nprocs=world, join=True) # type: ignore


if __name__ == "__main__":
    main()
