"""统一模型替换入口。

参考两处实现组合：
- **mm4**（`softmax/convert_softmax.py` + `testfull/convert_qwen.py`）：
  函数式 softmax 补丁（强制 eager 暴露显式 `F.softmax`）+ 模块替换兜底；
- **nonlinearity**（`dh_softmax/_module_options.py` + `replace_softmax`/`replace_rmsnorm`/
  `replace_layernorm`）：TorchFunctionMode 拦截 softmax + 按 scope 组合 norm 替换。

snn_full 统一为一个上下文管理器：

```python
from layers import replace_model
with replace_model(model, cfg, scope="both") as stats:
    output = model(**inputs)      # 退出自动恢复
```

scope（参考 nonlinearity ModuleOptions.scope）：
- "softmax"：只替换显式 softmax（torch.softmax / Tensor.softmax / F.softmax）
- "norm"：只替换归一化层（RMSNorm 风格 + torch.nn.LayerNorm）
- "mul"：只替换乘法（nn.Linear / matmul 注意力）
- "silu"：只替换 silu（torch.silu / F.silu / nn.SiLU，受 cfg.replace_silu 开关控制）
- "both"：全部（默认；silu 仅在 cfg.replace_silu=True 时替换）

模块缺失（如模型无 LayerNorm）时静默跳过，不报错；
sdpa/flash 注意力的 softmax 融合在核内，需 eager attention 才能被拦截
（与 mm4 的结论一致）。
"""

from contextlib import ExitStack, contextmanager

from snn_ops.config import SnnFullConfig

from .linear import replace_attention_mul, replace_linear_mul
from .norm import replace_layernorm, sn_layernorm
from .rmsnorm import replace_rmsnorm
from .silu import replace_silu, sn_silu
from .softmax import replace_softmax, sn_softmax

SCOPES = ("both", "softmax", "norm", "mul", "silu")


@contextmanager
def replace_model(model, cfg: SnnFullConfig, scope: str = "both"):
    """模型级替换：按 scope 组合 softmax / 归一化 / 乘法替换，退出恢复。"""
    if scope not in SCOPES:
        raise ValueError(f"scope 必须是 {SCOPES} 之一，得到 {scope!r}")
    stats = {}
    with ExitStack() as stack:
        if scope in ("both", "softmax"):
            stats["softmax"] = stack.enter_context(replace_softmax(cfg=cfg))
        if scope in ("both", "norm"):
            try:
                stats["rmsnorm"] = stack.enter_context(replace_rmsnorm(model, cfg=cfg))
            except ValueError:
                pass                                    # 模型无 RMSNorm 风格模块
            try:
                stats["layernorm"] = stack.enter_context(replace_layernorm(model, cfg))
            except ValueError:
                pass                                    # 模型无 LayerNorm
        if scope in ("both", "mul"):
            try:
                stats["linear_mul"] = stack.enter_context(replace_linear_mul(model, cfg=cfg))
            except ValueError:
                pass
            stats["attention_mul"] = stack.enter_context(replace_attention_mul(cfg=cfg))
        if (scope == "silu" or (scope == "both" and cfg.replace_silu)):
            stats["silu"] = stack.enter_context(replace_silu(cfg=cfg))
        yield stats
