"""layers — 模型层替换（softmax / norm / linear+attention / 统一入口）。

统一由 snn_ops.config.SnnFullConfig 驱动：
- softmax：sn_softmax（T2D3 换底 + 近似指数 + 近似倒数）+ replace_softmax
  （TorchFunctionMode 拦截 eager 全部显式 softmax）；
- rmsnorm/layernorm：sn_rmsnorm / sn_layernorm + replace_rmsnorm / replace_layernorm；
- linear/attention：sn_linear / replace_linear_mul / sn_matmul /
  replace_attention_mul / sn_attention（T2D3 映射乘法）；
- 统一入口：replace_model（按 scope 组合，参考 mm4 / nonlinearity）。
"""

from .linear import replace_attention_mul, replace_linear_mul, sn_attention, sn_linear, sn_matmul
from .model_replace import replace_model
from .norm import replace_layernorm, sn_layernorm
from .rmsnorm import replace_rmsnorm, sn_rmsnorm
from .silu import replace_silu, sn_silu
from .softmax import replace_softmax, sn_softmax

__all__ = [
    "sn_softmax", "replace_softmax", "sn_rmsnorm", "replace_rmsnorm",
    "sn_layernorm", "replace_layernorm", "sn_silu", "replace_silu",
    "sn_linear", "replace_linear_mul", "sn_matmul", "replace_attention_mul", "sn_attention",
    "replace_model",
]
