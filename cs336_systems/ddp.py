"""§5.2 单机数据并行基线：反向结束后，每个参数单独通信一次。"""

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
        # parameters() 默认按参数对象去重，共享权重的梯度已经由 Autograd 在本地累加。
        for param in self.module.parameters():
            grad = param.grad
            if grad is None:
                continue
            # all_reduce 原地写回总和。各 rank 的损失都是本地均值，因此再取一次平均。
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
            grad.div_(self.world_size)
