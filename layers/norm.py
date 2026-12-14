"""LayerNorm 层替换：均值 / 方差 + 近似根号 + 近似倒数 + 乘法开关。

计算顺序（与 nonlinearity/dh_softmax/layernorm 一致，差异见下）：
1. hidden = x（float64 内部计算）→ 均值 → 中心化；
2. 方差 = 均方；variance + eps → 近似根号（sqrt.py）+ 近似倒数（reciprocal.py）
   组成 inverse = 1/√(var+eps)（snn_full 语义级联）；
3. normalized = inverse · centered · weight + bias。

与 dh LayerNorm 的差异：不减公共锚点（snn_full 乘法映射对常数行同样
中心化到 0）；乘法用 T2D3 映射（replace_layernorm_mul 控制）而非移位加法。
replace_layernorm(model, cfg) 适用于 torch.nn.LayerNorm 模块。
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial

import torch

from snn_ops import torch_ops as ops
from snn_ops.config import SnnFullConfig


def sn_layernorm(input: torch.Tensor, weight: torch.Tensor = None,
                 bias: torch.Tensor = None, eps: float = 1e-5,
                 *, cfg: SnnFullConfig) -> torch.Tensor:
    """LayerNorm 的近似实现（float64 内部计算），保持输入 dtype。"""
    device = str(input.device)
    use_mul = cfg.replace_layernorm_mul
    mapping = ops.mul_mapping(cfg.mul.d_list, cfg.mul.use_round, device) if use_mul else None

    def mul(a, b):
        return ops.mul_value(a, b, mapping) if use_mul else a * b

    hidden = input.to(torch.float64)
    dims = tuple(range(-1, 0))                     # normalized_shape = 最后一维（通用版见替换）
    width = input.shape[-1]
    inverse_width = torch.tensor(1.0 / width, dtype=torch.float64, device=input.device)

    mean = mul(inverse_width, hidden.sum(dim=dims, keepdim=True))
    centered = hidden - mean
    variance = mul(inverse_width, mul(centered, centered).sum(dim=dims, keepdim=True))
    root = ops.sqrt_value(variance + eps, cfg.sqrt)
    inverse = ops.div_value(root, cfg.division)
    normalized = mul(inverse, centered)
    if weight is not None:
        normalized = mul(weight.to(torch.float64), normalized)
    if bias is not None:
        normalized = normalized + bias.to(torch.float64)
    return normalized.to(input.dtype)


@dataclass
class _PatchStats:
    modules: int = 0
    calls: int = 0


@contextmanager
def replace_layernorm(model, cfg: SnnFullConfig):
    """临时替换模型内 torch.nn.LayerNorm 的 forward（退出自动恢复）。"""
    modules = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]
    stats = _PatchStats(modules=len(modules))
    device = None  # 运行时从输入取
    mapping_cache = {}

    def make_forward(module):
        normalized_shape = tuple(module.normalized_shape)
        dims = tuple(range(-len(normalized_shape), 0))
        width = 1
        for s in normalized_shape:
            width *= s

        def forward(input):
            dev = str(input.device)
            use_mul = cfg.replace_layernorm_mul
            mapping = mapping_cache.get(dev)
            if mapping is None and use_mul:
                mapping = ops.mul_mapping(cfg.mul.d_list, cfg.mul.use_round, dev)
                mapping_cache[dev] = mapping

            def mul(a, b):
                return ops.mul_value(a, b, mapping) if use_mul else a * b

            hidden = input.to(torch.float64)
            inverse_width = torch.tensor(1.0 / width, dtype=torch.float64, device=input.device)
            mean = mul(inverse_width, hidden.sum(dim=dims, keepdim=True))
            centered = hidden - mean
            variance = mul(inverse_width, mul(centered, centered).sum(dim=dims, keepdim=True))
            root = ops.sqrt_value(variance + module.eps, cfg.sqrt)
            inverse = ops.div_value(root, cfg.division)
            normalized = mul(inverse, centered)
            if module.weight is not None:
                normalized = mul(module.weight.to(torch.float64), normalized)
            if module.bias is not None:
                normalized = normalized + module.bias.to(torch.float64)
            stats.calls += 1
            return normalized.to(input.dtype)

        return forward

    with ExitStack() as state:
        from unittest.mock import patch
        for module in modules:
            state.enter_context(patch.object(module, "forward", make_forward(module)))
        yield stats
