"""linear / attention 的乘法替换：激活过 T2D3 映射后做普通矩阵乘。

mm4 语义：乘法 = multiplier × T2D3(operand)——操作数（激活 / 权重一侧的输入）
先经编码解码映射（build_lut 同一张 LUT），再与乘数（权重）相乘。

- sn_linear：nn.Linear 的函数式替换；replace_linear_mul(model, cfg) 上下文
  批量替换模型内 nn.Linear 的 forward。
- sn_matmul：注意力打分 / 聚合的矩阵乘；replace_attention_mul() 上下文把
  torch.matmul / Tensor.matmul 路由到映射乘法（捕获 eager 注意力路径，
  融合 SDPA/FlashAttention 需改用 eager）。
- sn_attention：完整 eager 注意力（sn_matmul + sn_softmax + sn_matmul）。

是否替换由 SnnFullConfig 的 replace_linear_mul / replace_attention_mul 控制。
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch.overrides import TorchFunctionMode

from snn_ops import torch_ops as ops
from snn_ops.config import SnnFullConfig

from .softmax import sn_softmax


def _mapped(x: torch.Tensor, cfg: SnnFullConfig, enabled: bool) -> torch.Tensor:
    if not enabled:
        return x
    mapping = ops.mul_mapping(cfg.mul.d_list, cfg.mul.use_round, str(x.device))
    return ops.mul_map_value(x, mapping, torch.float64).to(x.dtype)


def sn_linear(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor = None,
              *, cfg: SnnFullConfig, replace: bool = None) -> torch.Tensor:
    """y = linear(T2D3(x), W, b)：激活侧映射（replace_linear_mul 控制）。"""
    use = cfg.replace_linear_mul if replace is None else replace
    x = _mapped(input, cfg, use)
    return torch.nn.functional.linear(x.to(weight.dtype), weight, bias)


def sn_matmul(a: torch.Tensor, b: torch.Tensor, *, cfg: SnnFullConfig,
              replace: bool = None) -> torch.Tensor:
    """a @ b，但 a（操作数）侧过 T2D3 映射（replace_attention_mul 控制）。"""
    use = cfg.replace_attention_mul if replace is None else replace
    a2 = _mapped(a, cfg, use)
    return torch.matmul(a2.to(b.dtype), b)


def sn_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                 *, cfg: SnnFullConfig, mask: torch.Tensor = None) -> torch.Tensor:
    """eager 注意力：scores = T2D3(q)·kᵀ/√d，probs = sn_softmax，out = T2D3(probs)·v。

    mask 为加性掩码（-inf / dtype 最小值表示屏蔽）或布尔掩码（True = 屏蔽）。
    """
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query 与 key 的最后一维必须相同")
    scale = query.shape[-1] ** -0.5
    scores = sn_matmul(query * scale, key.transpose(-2, -1), cfg=cfg)
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(mask, -torch.inf)
        else:
            scores = scores + mask
    probs = sn_softmax(scores, dim=-1, cfg=cfg, dtype=torch.float64)
    return sn_matmul(probs, value, cfg=cfg)


# ---------------------------------------------------------------------------
# 模型级替换
# ---------------------------------------------------------------------------

@dataclass
class _PatchStats:
    modules: int
    calls: int = 0


@contextmanager
def replace_linear_mul(model, *, cfg: SnnFullConfig):
    """临时替换模型内 nn.Linear 的 forward（退出时恢复）。"""
    modules = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    if not modules:
        raise ValueError("模型中没有 nn.Linear 模块")
    stats = _PatchStats(modules=len(modules))

    def make_forward(module):
        def forward(input):
            stats.calls += 1
            return sn_linear(input, module.weight, module.bias, cfg=cfg)
        return forward

    with ExitStack() as state:
        for module in modules:
            original = vars(module).get("forward")
            if original is not None:
                state.callback(setattr, module, "forward", original)
            else:
                state.callback(delattr, module, "forward")
            module.forward = make_forward(module)
        yield stats


class replace_attention_mul(TorchFunctionMode):
    """把 torch.matmul / Tensor.matmul 路由到映射乘法（eager 注意力路径）。

    注意：nn.Linear 走 F.linear，不会被此模式捕获（用 replace_linear_mul）；
    融合 SDPA / FlashAttention 在核内做乘法，必须切换 eager 实现。
    """

    def __init__(self, *, cfg: SnnFullConfig):
        super().__init__()
        self.cfg = cfg
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.matmul, torch.Tensor.matmul) and len(args) >= 2:
            self.calls += 1
            return sn_matmul(args[0], args[1], cfg=self.cfg)
        return func(*args, **kwargs)
