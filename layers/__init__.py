"""layers — 模型层替换（softmax / rmsnorm / linear+attention）。

统一由 snn_ops.config.SnnFullConfig 驱动：
- softmax：sn_softmax（T2D3 换底 + 近似指数 + 近似倒数）；
- rmsnorm：sn_rmsnorm / replace_rmsnorm（近似根号 + 近似倒数 + 乘法开关）；
- linear/attention：sn_linear / replace_linear_mul / sn_matmul /
  replace_attention_mul / sn_attention（T2D3 映射乘法）。
"""

from .linear import replace_attention_mul, replace_linear_mul, sn_attention, sn_linear, sn_matmul
from .rmsnorm import replace_rmsnorm, sn_rmsnorm
from .softmax import sn_softmax

__all__ = [
    "sn_softmax", "sn_rmsnorm", "replace_rmsnorm",
    "sn_linear", "replace_linear_mul", "sn_matmul", "replace_attention_mul", "sn_attention",
]
