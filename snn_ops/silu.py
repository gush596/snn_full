"""silu(x) = x·σ(x) = x·(1/(1+e^-x))—— 复用统一算子（指数 + 除法 + 乘法）。

分支避免指数上溢：
- x ≥ 0：σ = 1/(1+e^-x)，e^-x ∈ (0,1]；
- x < 0：σ = e^x/(1+e^x)，e^x ∈ (0,1)。

乘法是否替换的开关（replace_mul）：
- True：x·σ(x)、σ 分子里的乘法、x·log2e 缩放均走 SNN 化乘法（multiply.mul_value）；
- False：普通浮点乘法。
"""

import numpy as np

from .config import ApproxConfig, MulConfig
from .multiply import build_lut, mul_value
from .tables import div_value, exp_value

LOG2E = 1.4426950408889634


def _sigmoid(x: float, exp_cfg: ApproxConfig, div_cfg: ApproxConfig, mul: callable) -> float:
    if x >= 0.0:
        e = exp_value(mul(-x, LOG2E), exp_cfg)          # e^-x ∈ (0,1]
        return div_value(1.0 + e, div_cfg)              # σ = 1/(1+e^-x)
    e = exp_value(mul(x, LOG2E), exp_cfg)               # e^x ∈ (0,1)
    return mul(e, div_value(1.0 + e, div_cfg))          # σ = e^x·(1/(1+e^x))


def silu(x: float, *, exp_cfg: ApproxConfig, div_cfg: ApproxConfig,
         mul_cfg: MulConfig = None, replace_mul: bool = False) -> float:
    """silu 标量实现；replace_mul 控制内部乘法是否 SNN 化替换。"""
    if x == 0.0 or not np.isfinite(x):
        return x if np.isfinite(x) else float("nan")
    if replace_mul:
        if mul_cfg is None:
            raise ValueError("replace_mul=True 需要 mul_cfg")
        lut = build_lut(mul_cfg.d_list, mul_cfg.use_round)

        def mul(a, b):
            return mul_value(a, b, lut)
    else:
        def mul(a, b):
            return a * b
    sigma = _sigmoid(x, exp_cfg, div_cfg, mul)
    return mul(x, sigma)
