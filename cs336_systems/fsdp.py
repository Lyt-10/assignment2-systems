"""§7 单机 FSDP。按行分片大矩阵，保留 FP32 主权重和本地优化器状态。"""

from contextlib import nullcontext
from functools import partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from cs336_basics.model import Embedding, Linear
from torch import nn

from cs336_systems.ddp import NaiveDDP


class _Weight:
    """一个矩阵的本地分片，以及至多一次尚未消费的 All-Gather。"""

    def __init__(self, name: str, weight: torch.Tensor, dtype: torch.dtype, nvtx: bool):
        self.name = name
        self.dtype = dtype
        self.nvtx = nvtx
        self.world = dist.get_world_size()
        self.rows, width = weight.shape
        rows_per_rank = (self.rows + self.world - 1) // self.world
        self.padded_rows = rows_per_rank * self.world
        start = dist.get_rank() * rows_per_rank
        # 单独分配存储，不能用原矩阵的切片直接构造 Parameter，否则整块显存仍会被引用。
        local = weight.new_zeros((rows_per_rank, width), dtype=torch.float32)
        chunk = weight.detach()[start : start + rows_per_rank]
        local[:len(chunk)].copy_(chunk)
        self.param = nn.Parameter(local, requires_grad=weight.requires_grad)
        self.pending: tuple[dist.Work, torch.Tensor] | None = None
        self.gathers = 0
        self.scatters = 0

    def mark(self, phase: str):
        return torch.cuda.nvtx.range(f"{phase}/{self.name}") if self.nvtx else nullcontext()

    def start_gather(self, phase: str) -> None:
        if self.pending is not None:
            return
        with self.mark(phase):
            local = self.param.detach().to(self.dtype)
            full = local.new_empty((self.padded_rows, local.shape[1]))
            work = dist.all_gather_into_tensor(full, local, async_op=True)
            if not isinstance(work, dist.Work):
                raise RuntimeError("Expected an asynchronous All-Gather handle.")
            self.pending = work, full
            self.gathers += 1

    def take_weight(self) -> torch.Tensor:
        assert self.pending is not None
        work, full = self.pending
        self.pending = None
        with self.mark("wait_weight"):
            work.wait()
        return full[:self.rows]

    def reduce(self, grad: torch.Tensor) -> tuple[dist.Work, torch.Tensor]:
        # 每个 rank 的 dW 只反映本地样本。归约后只保留自己负责的行。
        with self.mark("reduce_scatter"):
            grad = grad.contiguous()
            if self.padded_rows != self.rows:
                grad = F.pad(grad, (0, 0, 0, self.padded_rows - self.rows))
            local = grad.new_empty(self.param.shape)
            work = dist.reduce_scatter_tensor(local, grad, async_op=True)
            if not isinstance(work, dist.Work):
                raise RuntimeError("Expected an asynchronous Reduce-Scatter handle.")
            self.scatters += 1
            return work, local

    def average(self, reduction: tuple[dist.Work, torch.Tensor]) -> torch.Tensor:
        work, local = reduction
        work.wait()
        return local.float().div_(self.world)


class _LinearFunction(torch.autograd.Function):
    """Y = X Wᵀ。只保存输入和分片信息，不让 Autograd 把完整 W 留到反向。"""

    @staticmethod
    def forward(ctx, x, shard, weight):
        ctx.weight = weight
        ctx.save_for_backward(x)
        full = weight.take_weight()
        with weight.mark("linear_compute"):
            return F.linear(x, full)

    @staticmethod
    def backward(ctx, *grad_outputs):
        (dy,) = grad_outputs
        (x,) = ctx.saved_tensors
        weight: _Weight = ctx.weight
        # dW = dYᵀ X 不依赖 W，可以与取回 W 的通信重叠。
        if ctx.needs_input_grad[0]:
            weight.start_gather("backward_gather")
        reduction = None
        if ctx.needs_input_grad[1]:
            dw = dy.reshape(-1, dy.shape[-1]).T @ x.reshape(-1, x.shape[-1])
            reduction = weight.reduce(dw)
        # dX = dY W。在计算 dX 时让 Reduce-Scatter 继续执行。
        dx = dy @ weight.take_weight() if ctx.needs_input_grad[0] else None
        local_grad = weight.average(reduction) if reduction is not None else None
        return dx, local_grad, None


class _EmbeddingWeight(torch.autograd.Function):
    """Embedding 反向只需索引和上游梯度，不必重新收集词表。"""

    @staticmethod
    def forward(ctx, shard, weight):
        ctx.weight = weight
        return weight.take_weight()

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad,) = grad_outputs
        weight: _Weight = ctx.weight
        return weight.average(weight.reduce(grad)), None


class _ShardedLinear(Linear):
    def __init__(self, spec: _Weight, bias: nn.Parameter | None):
        nn.Module.__init__(self)
        self.spec = spec
        self.weight = spec.param
        self.bias = bias

    def forward(self, x):
        y = _LinearFunction.apply(x.to(self.spec.dtype), self.weight, self.spec)
        return y if self.bias is None else y + self.bias.to(self.spec.dtype)


class _ShardedEmbedding(Embedding):
    def __init__(self, spec: _Weight, layer: nn.Module):
        nn.Module.__init__(self)
        self.spec = spec
        self.weight = spec.param
        self.padding_idx = getattr(layer, "padding_idx", None)
        self.scale_grad_by_freq = getattr(layer, "scale_grad_by_freq", False)

    def forward(self, token_ids):
        full = _EmbeddingWeight.apply(self.weight, self.spec)
        with self.spec.mark("embedding_compute"):
            return F.embedding(token_ids, full, padding_idx=self.padding_idx, scale_grad_by_freq=self.scale_grad_by_freq)


class _Prefetch:
    """首轮记录实际执行顺序。后续每次只提前准备紧接着要使用的一个矩阵。"""

    def __init__(self):
        self.previous: list[_Weight] = []
        self.current: list[_Weight] = []
        self.ahead: _Weight | None = None

    def discard(self):
        if self.ahead is not None:
            self.ahead.take_weight()
            self.ahead = None

    def before_layer(self, spec: _Weight, module, inputs):
        if self.ahead is not spec:
            self.discard()  # 动态分支改变了执行顺序，丢弃猜错的预取。
        self.ahead = None
        spec.start_gather("forward_gather")
        self.current.append(spec)
        i = len(self.current)
        if i < len(self.previous) and self.previous[i - 1] is spec and self.previous[i] is not spec:
            self.ahead = self.previous[i]
            self.ahead.start_gather("forward_prefetch")


class FSDP(NaiveDDP):
    """各 rank 按相同顺序执行模型，分片前由 rank 0 同步初始化。"""

    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None, *, nvtx: bool = False):
        super().__init__(module)
        self.compute_dtype = compute_dtype or torch.float32
        self.last_all_gathers = 0
        self.last_reduce_scatters = 0
        self._prefetch = _Prefetch()
        self._shards: dict[torch.Tensor, _Weight] = {}
        # 共享参数只切一次。保留原来的模块路径，便于对照未分片模型的参数名。
        shared: dict[int, _Weight] = {}
        for name, layer in list(module.named_modules(remove_duplicate=False)):
            if not isinstance(layer, (Linear, Embedding, nn.Linear, nn.Embedding)):
                continue
            if isinstance(layer, nn.Embedding) and (layer.max_norm is not None or layer.sparse):
                raise ValueError("FSDP requires dense embeddings without max_norm.")
            key = id(layer.weight)
            if key not in shared:
                shared[key] = _Weight(name, layer.weight, self.compute_dtype, nvtx)
            spec = shared[key]
            self._shards[spec.param] = spec
            if isinstance(layer, (Linear, nn.Linear)):
                wrapped = _ShardedLinear(spec, getattr(layer, "bias", None))
            else:
                wrapped = _ShardedEmbedding(spec, layer)
            wrapped.register_forward_pre_hook(partial(self._prefetch.before_layer, spec))
            if name:
                self.module.set_submodule(name, wrapped)
            else:
                self.module = wrapped

    def forward(self, *args, **kwargs):
        plan = self._prefetch
        plan.previous, plan.current = plan.current, []
        try:
            # RoPE 缓存为 FP32，Q/K 可能被提升到 FP32。保持注意力矩阵乘法的输入精度一致。
            if self.compute_dtype != torch.float32:
                device = next(self.module.parameters()).device.type
                with torch.autocast(device, dtype=self.compute_dtype):
                    return self.module(*args, **kwargs)
            return self.module(*args, **kwargs)
        finally:
            plan.discard()

    @torch.no_grad()
    def finish_gradient_synchronization(self) -> None:
        # 大矩阵的梯度已在反向中归约到本地分片。只有 RMSNorm、偏置等副本需要 All-Reduce。
        self.last_all_gathers = 0
        self.last_reduce_scatters = 0
        for spec in self._shards.values():
            self.last_all_gathers += spec.gathers
            self.last_reduce_scatters += spec.scatters
            spec.gathers = spec.scatters = 0
        self.last_reductions = self.last_reduce_scatters
        for param in self.module.parameters():
            if param.grad is not None and param not in self._shards:
                dist.all_reduce(param.grad)
                param.grad.div_(self.world_size)
                self.last_reductions += 1

    @torch.no_grad()
    def gather_full_params(self) -> dict[str, torch.Tensor]:
        """仅用于验证或导出，训练步骤不需要重建整套模型。"""
        result = {}
        for name, param in self.module.named_parameters():
            spec = self._shards.get(param)
            if spec is None:
                result[name] = param.detach().clone()
            else:
                full = param.new_empty((spec.padded_rows, param.shape[1]))
                dist.all_gather_into_tensor(full, param.detach())
                result[name] = full[:spec.rows]
        return result
