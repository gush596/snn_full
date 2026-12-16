"""rmsnorm 层替换：近似根号 + 近似倒数归一（统一配置驱动）。

计算顺序（与 nonlinearity/dh_softmax/_rmsnorm.py 一致）：
1. 平方和 / hidden_size（replace_rmsnorm_mul 控制 T2D3 映射乘法）；
2. 均方 + eps → 近似根号（sqrt.py，由 cfg.sqrt 驱动，两种缩放选择）；
3. 近似倒数（reciprocal.py，由 cfg.division 驱动）得到归一化因子；
4. 归一化 + 原有 weight。

与 dh_softmax 的差异：1/√· 的组合按 snn_full 语义直接级联
（inverse = 1/sqrt(x) = div_value(sqrt_value(x))），计算在 float64 中进行。
replace_rmsnorm(model, cfg) 适用于任何 forward(hidden_states) 且带
weight + variance_epsilon/eps 属性的 RMSNorm 风格模块（如 HF Llama/Qwen3）。
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch

from snn_ops import fast_ops as ops
from snn_ops.config import SnnFullConfig


def _plain_prod(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ops.plain_prod(a, b)


def sn_rmsnorm(input: torch.Tensor, weight: torch.Tensor = None, eps: float = 1e-6,
               *, cfg: SnnFullConfig) -> torch.Tensor:
    """把最后一维归一化（乘积按操作数精度选 float32/float64，与旧 float64 链同值），
    再乘原有 weight。sqrt/div 走查表（与 torch_ops 逐位一致）。"""
    device = str(input.device)
    use_mul = cfg.replace_rmsnorm_mul
    mapping = ops.mul_mapping(cfg.mul.d_list, cfg.mul.use_round, device) if use_mul else None

    def mul(a, b):
        return ops.mul_value(a, b, mapping) if use_mul else _plain_prod(a, b)

    square = mul(input, input)
    inverse_width = torch.tensor(1.0 / input.shape[-1], dtype=torch.float64, device=input.device)
    mean_square = mul(inverse_width, square.sum(dim=-1, keepdim=True, dtype=torch.float64))

    root = ops.sqrt_value(mean_square + eps, cfg.sqrt)
    inverse = ops.div_value(root, cfg.division)
    normalized = mul(inverse, input).to(input.dtype)
    if weight is None:
        return normalized
    return mul(weight, normalized).to(torch.promote_types(weight.dtype, normalized.dtype))


@dataclass
class _PatchStats:
    modules: int
    calls: int = 0


def _module_eps(module) -> float:
    for attr in ("variance_epsilon", "eps", "epsilon"):
        if hasattr(module, attr):
            value = getattr(module, attr)
            return float(value) if value is not None else 0.0   # torch RMSNorm 的 eps 可为 None（精确均方根）
    raise AttributeError(f"{type(module).__name__} 没有 variance_epsilon/eps 属性")


@contextmanager
def replace_rmsnorm(model, *, cfg: SnnFullConfig):
    """临时替换模型内 RMSNorm 风格模块的 forward（退出时恢复）。"""
    modules = []
    for module in model.modules():
        if "forward" not in dir(module):
            continue
        name = type(module).__name__.lower()
        if "rmsnorm" in name and hasattr(module, "weight"):
            modules.append(module)
    if not modules:
        raise ValueError("模型中没有 RMSNorm 风格模块")
    stats = _PatchStats(modules=len(modules))

    def make_forward(module):
        eps = _module_eps(module)

        def forward(hidden_states):
            stats.calls += 1
            return sn_rmsnorm(hidden_states, module.weight, eps, cfg=cfg)
        return forward

    with ExitStack() as state:
        for module in modules:
            original = vars(module).get("forward")
            if original is not None:
                state.callback(setattr, module, "forward", original)
            else:
                state.callback(_delete_forward, module)
            module.forward = make_forward(module)
        yield stats


def _delete_forward(module):
    """删除实例上的 forward 覆盖（容忍已不存在）。"""
    try:
        delattr(module, "forward")
    except AttributeError:
        pass
