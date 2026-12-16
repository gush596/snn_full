"""silu 层替换：x·σ(x) = x·(1/(1+e^-x))，复用统一算子（指数 + 除法 + 乘法）。

与 snn_ops/silu.py 标量语义逐位一致（分 x≥0 / x<0 两支避免指数上溢）：
- x ≥ 0：σ = 1/(1+e^-x)；x < 0：σ = e^x·(1/(1+e^x))；
- replace_silu_mul（SnnFullConfig.silu_replace_mul）控制内部乘法是否 T2D3 映射；
- x==0 输出 0，非有限输入输出 nan（与标量一致）。

replace_silu(cfg)：TorchFunctionMode 拦截 eager 路径上所有显式 silu 调用
（torch.silu / Tensor.silu / F.silu，nn.SiLU 模块 forward 亦走 F.silu）。
"""

import torch

from snn_ops import fast_ops as ops
from snn_ops.config import SnnFullConfig

LOG2E = 1.4426950408889634

# 各 torch 版 silu 入口（torch.silu 不存在于部分版本，用 getattr 容错）
_SILU_FUNCS = tuple(f for f in (getattr(torch.nn.functional, "silu", None),
                               getattr(torch.Tensor, "silu", None),
                               getattr(torch, "silu", None)) if f is not None)


def sn_silu(input: torch.Tensor, *, cfg: SnnFullConfig) -> torch.Tensor:
    """silu 的近似实现（与标量语义逐位一致），保持输入 dtype。

    融合优化：x≥0 用的 e^-x 与 x<0 用的 e^x 输入同为 -|x|·log2e（逐元素相同），
    故两支共用一次 exp/一次 div（结果与分支各自计算逐位一致）。
    """
    device = str(input.device)
    use_mul = cfg.silu_replace_mul
    mapping = ops.mul_mapping(cfg.mul.d_list, cfg.mul.use_round, device) if use_mul else None
    log2e = torch.tensor(LOG2E, dtype=torch.float64, device=input.device)

    def mul(a, b):
        return ops.mul_value(a, b, mapping) if use_mul else ops.plain_prod(a, b)

    x = input
    neg_abs = -x.abs()                                  # -|x|：两支共用（±0 语义一致）
    t = mul(neg_abs, log2e)                             # = mul(-x, log2e) / mul(x, log2e)（按支）
    e = ops.exp_value(t, cfg.exp, dtype=torch.float16)  # e^{-|x|}（FP16 值紧凑存储）
    sigma_pos = ops.div_value(e.to(torch.float32) + 1.0, cfg.division, dtype=torch.float16)
    sigma_neg = mul(e, sigma_pos)
    sigma = torch.where(x >= 0, sigma_pos, sigma_neg)
    out = mul(x, sigma)

    finite = torch.isfinite(x)
    result = torch.where(x == 0, x,
                         torch.where(finite, out, torch.full_like(out, float("nan"))))
    return result.to(input.dtype)


class replace_silu(torch.overrides.TorchFunctionMode):
    """拦截 eager 路径上所有 silu 调用（torch.silu / Tensor.silu / F.silu）。

    nn.SiLU 模块 forward 内部即 F.silu，同样被拦截。
    用法：`with replace_silu(cfg=cfg): model(**inputs)`；
    统一入口 layers.model_replace.replace_model（scope=both/silu）。
    """

    def __init__(self, *, cfg: SnnFullConfig):
        super().__init__()
        self.cfg = cfg
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in _SILU_FUNCS:
            input = kwargs.get("input", args[0] if args else None)
            self.calls += 1
            return sn_silu(input, cfg=self.cfg)
        return func(*args, **kwargs)
