"""CS336 §2.1.5，讲义第 7–8 页。直接运行此文件，依次观察累加误差和各层精度。"""

import torch
from torch import nn


def compare_accumulation():
    """保留讲义的四种写法，多打印几位小数，避免看不出差别。"""
    print("1. Accumulation: 1000 x 0.01 (CPU)")

    # 第一组：输入和累加器都是 FP32。
    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float32)
    print(f"FP32 -> FP32             {s.item():.10f}")

    # 第二组：每加一次，结果就要写回 FP16。
    s = torch.tensor(0, dtype=torch.float16)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float16)
    print(f"FP16 -> FP16             {s.item():.10f}")

    # 第三组：输入仍是 FP16，累加器改为 FP32。
    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float16)
    print(f"FP16 -> FP32 (implicit)  {s.item():.10f}")

    # 第四组：把已经存成 FP16 的输入显式转成 FP32，再相加。
    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        x = torch.tensor(0.01, dtype=torch.float16)
        s += x.type(torch.float32)
    print(f"FP16 -> FP32 (explicit)  {s.item():.10f}")


class ToyModel(nn.Module):
    """讲义 benchmarking_mixed_precision (a) 中的小模型。"""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.ln(x)
        x = self.fc2(x)
        return x


def show_layer_dtype(layer, inputs, output):
    # forward hook 在每层执行完后调用。只查看张量，不修改返回值。
    print(f"  {layer}: {inputs[0].dtype} -> {output.dtype}")


def compare_autocast():
    if not torch.cuda.is_available():
        print("\nSkipping ToyModel: CUDA is unavailable.")
        return

    print(f"\n2. ToyModel: {torch.cuda.get_device_name()} | torch {torch.__version__}")
    torch.manual_seed(42)
    # 用同一组 FP32 参数和输入比较两种精度。4 个样本，每个 8 个特征，分为 3 类。
    model = ToyModel(in_features=8, out_features=3).cuda()
    x = torch.randn(4, 8, device="cuda")
    labels = torch.tensor([0, 1, 2, 0], device="cuda")
    for layer in model.children():
        layer.register_forward_hook(show_layer_dtype)

    dtypes = [torch.float16]
    if torch.cuda.is_bf16_supported(including_emulation=False):
        dtypes.append(torch.bfloat16)

    for dtype in dtypes:
        print(f"\nautocast = {dtype}")
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype):
            print("  parameter dtypes:", {p.dtype for p in model.parameters()})
            logits = model(x)
            # 讲义未指定损失函数。这里选择 PyTorch 内置交叉熵。
            loss = nn.functional.cross_entropy(logits, labels)
            print(f"  logits: {logits.dtype} | cross_entropy: {loss.dtype}")

        # 退出 autocast 后反向传播，只观察参数梯度，不更新权重。
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is None:
                raise RuntimeError(f"Missing gradient for {name}")
            print(f"  {name}.grad: {param.grad.dtype}")


if __name__ == "__main__":
    compare_accumulation()
    compare_autocast()
