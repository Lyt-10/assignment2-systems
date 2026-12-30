"""§5.2–5.3 单机数据并行。每次 backward 后、更新参数前调用一次梯度同步。"""

import torch
import torch.distributed as dist
from torch import nn


class NaiveDDP(nn.Module):
    """各 rank 使用相同的模型结构、相同的参与求导参数和等大的本地批次。"""

    def __init__(self, module: nn.Module):
        super().__init__()
        # 注册为子模块，外层的 parameters()、train() 等操作会递归作用于原模型。
        self.module = module
        self.world_size = dist.get_world_size()
        self.last_reductions = 0  # 上一步实际发起的梯度 All-Reduce 次数，不含初始化广播。

        # 冻结的参数也可能参与前向计算。初始化同步不应进入 Autograd 计算图。
        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param, src=0)
            for buffer in self.module.buffers():
                dist.broadcast(buffer, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @torch.no_grad()
    def finish_gradient_synchronization(self) -> None:
        """在 loss.backward() 之后、optimizer.step() 之前调用一次。"""
        self.last_reductions = 0
        # parameters() 默认按参数对象去重，共享权重的梯度已经由 Autograd 在本地累加。
        for param in self.module.parameters():
            grad = param.grad
            if grad is None:
                continue
            # all_reduce 原地写回总和。各 rank 的损失都是本地均值，因此再取一次平均。
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
            grad.div_(self.world_size)
            self.last_reductions += 1


class FlatDDP(NaiveDDP):
    """§5.3.1 反向结束后，把单设备上的稠密梯度合并为一次通信。"""

    @torch.no_grad()
    def finish_gradient_synchronization(self) -> None:
        grads = [p.grad for p in self.module.parameters() if p.grad is not None]
        self.last_reductions = 0
        if not grads:
            return

        # 所有 rank 按一致的参数顺序打包。形状不同的梯度拉成一维后就可以拼在一起。
        flat = torch.cat([grad.reshape(-1) for grad in grads])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        self.last_reductions = 1
        flat.div_(self.world_size)

        # split 只产生视图。把平均值写回原有的 .grad，优化器才会读到同步后的梯度。
        parts = flat.split([grad.numel() for grad in grads])
        for grad, part in zip(grads, parts, strict=True):
            grad.copy_(part.view_as(grad))


class OverlapDDP(NaiveDDP):
    """§5.3.2 每个梯度就绪时立即通信。各 rank 需按相同顺序产生梯度。"""

    def __init__(self, module: nn.Module):
        super().__init__(module)
        # 钩子只引用列表，避免通过 self 间接持有整个模型。
        pending: list[tuple[dist.Work, torch.Tensor]] = []
        self._pending = pending

        def start_all_reduce(param: torch.Tensor) -> None:
            # 钩子收到的是参数本身。此时共享权重的各条路径已经累加到 .grad。
            grad = param.grad
            if grad is not None:
                work = dist.all_reduce(grad, op=dist.ReduceOp.SUM, async_op=True)
                if not isinstance(work, dist.Work):
                    raise RuntimeError("Expected an asynchronous All-Reduce handle for this rank.")
                pending.append((work, grad))

        for param in self.module.parameters():
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(start_all_reduce)

    @torch.no_grad()
    def finish_gradient_synchronization(self) -> None:
        # 若在钩子里就 wait，下一层的反向计算也会被迫等待通信。
        self.last_reductions = len(self._pending)
        for work, grad in self._pending:
            work.wait()  # CUDA 下让当前流后续的操作等到归约结果可用。
            grad.div_(self.world_size)
        self._pending.clear()
