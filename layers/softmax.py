"""softmax 层替换：T2D3 换底 + 近似指数 + 近似倒数归一（统一配置驱动）。

计算顺序（与 nonlinearity/dh_softmax/_softmax.py 一致）：
1. 换底到 log2 域：y = T2D3(x)·log2e（replace_softmax_mul 控制 T2D3 映射）；
2. 减行最大值（-inf 掩码行按 -inf 处理，整行掩码输出 0）；
3. 指数差 → 近似 2^delta（exp.py 的查表+进位 / 系数表+LOD，由 cfg.exp 驱动）；
4. 归一：权重和 → 近似倒数（reciprocal.py，由 cfg.division 驱动）× T2D3(权重)。

与 dh_softmax 的差异：倒数不做 clamp_min(1)（snn_full 的倒数按 frexp 缩放，
对任意正数成立）；行和为 0（整行掩码）时输出 0。计算在 float64 中进行，
与 snn_ops 标量路径一致。
"""

import torch

from snn_ops import fast_ops as ops
from snn_ops.config import SnnFullConfig

LOG2E = 1.4426950408889634


class replace_softmax(torch.overrides.TorchFunctionMode):
    """拦截 eager 路径上所有 softmax 调用（torch.softmax / Tensor.softmax /
    F.softmax）路由到 sn_softmax——与 nonlinearity 的 replace_softmax（
    TorchFunctionMode）同思路，覆盖注意力与其它全部显式 softmax。

    用法：`with replace_softmax(cfg=cfg): model(**inputs)`（也可直接用
    layers.model_replace.replace_model 统一入口）。
    需 eager attention（sdpa/flash 的 softmax 融合在核内，无显式调用）。
    """

    def __init__(self, *, cfg: SnnFullConfig):
        super().__init__()
        self.cfg = cfg
        self.calls = 0

    def _compute(self, input, dim=-1, dtype=None):
        self.calls += 1
        return sn_softmax(input, dim, cfg=self.cfg, dtype=dtype)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.softmax, torch.Tensor.softmax, torch.nn.functional.softmax):
            if func is torch.nn.functional.softmax:
                params = dict(zip(("input", "dim", "dtype"), args)) if args else {}
                params.update(kwargs)
                if params.get("dim") is None:
                    params["dim"] = torch.nn.functional._get_softmax_dim(
                        "softmax", params["input"].ndim, 3)
                return self._compute(params["input"], params.get("dim", -1),
                                     params.get("dtype"))
            input = kwargs.get("input", args[0] if args else None)
            dim = kwargs.get("dim", args[1] if len(args) > 1 else -1)
            dtype = kwargs.get("dtype", args[2] if len(args) > 2 else None)
            return self._compute(input, -1 if dim is None else dim, dtype)
        return func(*args, **kwargs)


def _attention_mask(input: torch.Tensor) -> torch.Tensor:
    # eager 注意力的加性掩码用 -inf 或 dtype 最小值表示。
    return torch.isneginf(input) | (input == torch.finfo(input.dtype).min)


def sn_softmax(input: torch.Tensor, dim: int = -1, *, cfg: SnnFullConfig,
               dtype: torch.dtype = None) -> torch.Tensor:
    """推理用近似 softmax。负无穷（或 dtype 最小值）视为掩码；整行掩码返回 0。

    显存优化：注意力矩阵（dim=-1 且倒数第二维为查询行）超过
    cfg.softmax_query_chunk 时按查询行分块——各查询行的 max/sum 独立，
    分块与整算**逐位一致**，但峰值中间量从 [.., S, S] 降为 [.., chunk, S]。
    """
    if not input.is_floating_point():
        raise TypeError("sn_softmax 期望浮点输入")
    if input.numel() == 0:
        return input.softmax(dim, dtype=dtype)
    chunk = cfg.softmax_query_chunk
    if (chunk and input.dim() >= 2 and dim in (-1, input.dim() - 1)
            and input.size(-2) > chunk):
        outs = [sn_softmax(input[..., s:s + chunk, :], dim, cfg=cfg, dtype=dtype)
                for s in range(0, input.size(-2), chunk)]
        return torch.cat(outs, dim=-2)
    device = str(input.device)
    use_mul = cfg.replace_softmax_mul
    mapping = ops.mul_mapping(cfg.mul.d_list, cfg.mul.use_round, device) if use_mul else None
    log2e = torch.tensor(LOG2E, dtype=torch.float64, device=input.device)

    y = ops.mul_value(input, log2e, mapping) if use_mul else input.to(torch.float64) * LOG2E
    masked = _attention_mask(input)
    y.masked_fill_(masked, -torch.inf)
    maximum = y.amax(dim=dim, keepdim=True)
    delta = y.sub_(maximum.masked_fill(maximum.isneginf(), 0))

    # exp/div 查表（与 torch_ops 逐位一致）；FP16 值张量用 float16 紧凑存储（转换无损）
    weights = ops.exp_value(delta, cfg.exp, dtype=torch.float16)
    weights.masked_fill_(masked, 0.0)
    numerator = ops.mul_map_value(weights, mapping, torch.float16) if use_mul else weights

    total = weights.sum(dim=dim, keepdim=True, dtype=torch.float64)
    positive = total > 0
    inverse = ops.div_value(total.clamp_min(torch.finfo(torch.float64).tiny), cfg.division)
    result = numerator * torch.where(positive, inverse, torch.zeros_like(inverse))

    invalid = (input.isnan() | input.isposinf()).any(dim=dim, keepdim=True)
    return result.masked_fill(invalid, torch.nan).to(dtype or input.dtype)
