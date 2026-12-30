"""§6 优化器状态分片。DDP 先同步梯度，各 rank 分工更新参数，再广播新权重。"""

from collections.abc import Callable
from typing import Any, overload

import torch
import torch.distributed as dist


class ShardedOptimizer(torch.optim.Optimizer):
    """外层保留完整的参数组供 zero_grad 使用，内层优化器只管理本 rank 的参数。"""

    def __init__(self, params, optimizer_cls: type[torch.optim.Optimizer], **kwargs):
        self.rank = dist.get_rank()
        self._loads = [0] * dist.get_world_size()
        self._owners: dict[torch.Tensor, int] = {}
        self._local: torch.optim.Optimizer | None = None

        # 父类构造时就会调用下面的 add_param_group，因此必须先准备好分片信息。
        super().__init__(params, defaults=kwargs)
        local_groups = [self._local_group(group) for group in self.param_groups]
        self._local = optimizer_cls(local_groups, **kwargs)
        # 共享引用便于统计本地状态，不复制 m、v。补齐优化器提供的默认超参数。
        self.state = self._local.state
        self.defaults = self._local.defaults
        for group in self.param_groups:
            for key, value in self.defaults.items():
                group.setdefault(key, value)

    def _local_group(self, group: dict[str, Any]) -> dict[str, Any]:
        # 保留各组独立的学习率、权重衰减等设置。空组也保留，以便两套参数组一一对应。
        indices = [i for i, p in enumerate(group["params"]) if self._owners[p] == self.rank]
        local = dict(group)
        local["params"] = [group["params"][i] for i in indices]
        if "param_names" in group:
            local["param_names"] = [group["param_names"][i] for i in indices]
        return local

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        # 整个张量交给同一张卡。优先分配大张量，负载相同时选编号最小的 rank。
        for param in sorted(group["params"], key=lambda p: p.numel(), reverse=True):
            if param not in self._owners:
                owner = self._loads.index(min(self._loads))
                self._owners[param] = owner
                self._loads[owner] += param.numel()

        # 训练中新增参数组时，只分配新参数，不移动已经建立的优化器状态。
        if self._local is not None:
            self._local.add_param_group(self._local_group(group))

    @overload
    def step(self, closure: None = None, **kwargs) -> None: ...

    @overload
    def step[T](self, closure: Callable[[], T], **kwargs) -> T: ...

    def step(self, closure: Callable | None = None, **kwargs) -> Any:
        assert self._local is not None
        # 学习率调度器修改的是外层参数组。更新前把这些设置传给内层优化器。
        for group, local in zip(self.param_groups, self._local.param_groups, strict=True):
            for key in self.defaults:
                local[key] = group[key]
        if closure is not None:
            kwargs["closure"] = closure
        loss = self._local.step(**kwargs)

        # 所有 rank 按相同顺序参与广播，每个张量的源是刚刚更新它的 rank。
        with torch.no_grad():
            for param, owner in self._owners.items():
                dist.broadcast(param, src=owner)
        return loss
