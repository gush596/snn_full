"""模型替换功能（layers/model_replace）测试：softmax / norm / mul 三类替换。

- tiny 模型：nn.Linear + F.softmax + nn.LayerNorm + nn.RMSNorm + matmul。
- 验证：替换生效（输出变化 + 统计计数）、退出恢复（输出还原）、
  scope 隔离、nn.Softmax 模块同样被拦截。
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from layers.model_replace import replace_model        # noqa: E402
from layers.norm import sn_layernorm                  # noqa: E402
from layers.silu import sn_silu, replace_silu         # noqa: E402
from snn_ops.config import main_config                # noqa: E402


def _cfg():
    kw = dict(mul_d_list=(3, 3),
              exp_d_list=(3, 3), exp_c1_len=3, exp_c2_len=3,
              division_d_list=(3, 3), division_c1_len=3, division_c2_len=3,
              sqrt_d_list=(3, 3), sqrt_c1_len=3, sqrt_c2_len=3)
    return main_config(**kw)


class TinyModel(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.attn = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)
        self.rms = nn.RMSNorm(dim)
        self.sm = nn.Softmax(dim=-1)
        self.act = nn.SiLU()
        self.dim = dim

    def forward(self, x):
        h = self.linear(x)
        q, k, v = self.attn(x), self.attn(x), self.attn(x)
        scores = q @ k.transpose(-1, -2) / self.dim ** 0.5
        attn = F.softmax(scores, dim=-1) @ v          # 显式 softmax（eager）
        h = self.ln(h + attn)
        h = self.rms(h)
        h = F.silu(h) * self.act(h)                   # 两处 silu（函数式 + nn.SiLU）
        return self.sm(h)


def test_replace_and_restore():
    torch.manual_seed(0)
    model = TinyModel().eval()
    x = torch.randn(2, 5, 8)
    with torch.inference_mode():
        base = model(x)
        cfg = _cfg()
        with replace_model(model, cfg, scope="both") as stats:
            replaced = model(x)
        restored = model(x)
    assert not torch.equal(base, replaced), "替换后输出应发生变化"
    assert torch.equal(base, restored), "退出后应恢复原输出"
    assert stats["softmax"].calls > 0, stats
    assert stats["layernorm"].calls > 0 and stats["rmsnorm"].calls > 0, stats
    assert stats["linear_mul"].calls >= 2 and stats["attention_mul"].calls > 0, stats
    print(f"  [PASS] 替换生效 + 恢复：softmax×{stats['softmax'].calls} "
          f"ln×{stats['layernorm'].calls} rms×{stats['rmsnorm'].calls} "
          f"linear×{stats['linear_mul'].calls} matmul×{stats['attention_mul'].calls}")


def test_scope_isolation():
    torch.manual_seed(0)
    model = TinyModel().eval()
    x = torch.randn(2, 5, 8)
    cfg = _cfg()
    with torch.inference_mode():
        base = model(x)
        with replace_model(model, cfg, scope="softmax") as stats:
            only_sm = model(x)
        with replace_model(model, cfg, scope="norm") as stats_n:
            only_norm = model(x)
    assert not torch.equal(base, only_sm)
    assert not torch.equal(base, only_norm)
    assert not torch.equal(only_sm, only_norm), "不同 scope 的输出应不同"
    assert "softmax" not in stats_n, "scope='norm' 不应替换 softmax"
    assert stats_n["layernorm"].modules == 1 and stats_n["rmsnorm"].modules == 1
    print("  [PASS] scope 隔离（softmax / norm 独立生效）")


def test_softmax_module_interception():
    torch.manual_seed(0)
    model = TinyModel().eval()
    x = torch.randn(2, 5, 8)
    cfg = _cfg()
    with torch.inference_mode():
        base = model(x)
        with replace_model(model, cfg, scope="softmax") as stats:
            replaced = model(x)
    assert stats["softmax"].calls >= 2, f"nn.Softmax 模块调用也应被拦截: {stats}"
    assert not torch.equal(base, replaced)
    print(f"  [PASS] nn.Softmax 模块拦截（calls={stats['softmax'].calls}）")


def test_sn_layernorm_function():
    torch.manual_seed(0)
    x = torch.randn(4, 8)
    ln = nn.LayerNorm(8)
    cfg = _cfg()
    ref = ln(x)
    got = sn_layernorm(x, ln.weight, ln.bias, ln.eps, cfg=cfg)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.allclose(got.float(), ref.float(), atol=2e-2), \
        (got.float().abs().max(), (got.float() - ref.float()).abs().max())
    print("  [PASS] sn_layernorm 与 nn.LayerNorm 近似一致（误差 <2e-2）")


def test_silu_replacement():
    """silu 替换：函数式 + nn.SiLU 均被拦截；与标量实现一致。"""
    torch.manual_seed(0)
    model = TinyModel().eval()
    x = torch.randn(2, 5, 8)
    cfg = _cfg()
    with torch.inference_mode():
        base = model(x)
        with replace_model(model, cfg, scope="silu") as stats:
            replaced = model(x)
        restored = model(x)
    assert "silu" in stats and stats["silu"].calls >= 2, stats
    assert not torch.equal(base, replaced), "silu 替换后输出应变化"
    assert torch.equal(base, restored), "退出后应恢复"
    # 与 snn_ops.silu 标量语义一致（float64）
    from snn_ops.silu import silu as silu_scalar
    vals = [-3.5, -0.7, -1e-9, 0.0, 1e-9, 0.5, 2.3, 7.7]
    xt = torch.tensor(vals, dtype=torch.float64)
    got = sn_silu(xt, cfg=cfg)
    for v, g in zip(vals, got.tolist()):
        want = silu_scalar(v, exp_cfg=cfg.exp, div_cfg=cfg.division,
                          mul_cfg=cfg.mul, replace_mul=True)
        assert g == want or (want != want and g != g), (v, g, want)
    print(f"  [PASS] silu 替换（calls={stats['silu'].calls}）+ 标量逐位一致（{len(vals)} 样本）")


def main():
    print("=== layers/model_replace ===")
    test_replace_and_restore()
    test_scope_isolation()
    test_softmax_module_interception()
    test_sn_layernorm_function()
    test_silu_replacement()
    print("全部通过 ✅")


if __name__ == "__main__":
    main()
